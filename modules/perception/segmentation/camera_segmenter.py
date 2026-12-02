"""CameraSegmenter: the segmentation of a camera that finds its players' masks itself (PERCEPTION.md, *The camera's
masks*): each crop batch of the segmentation's crops (`submit`, the crop step's image callback) is joined with the
camera's masks of its images (`submit_masks`, a camera's masks callback, `MaskJoin`), and each player's mask is cut
at the crop's box, brought to the crop's size and its edge moved onto the picture's by a guided filter, the color
crop its guide; on its own thread and CUDA stream (`utils.Stage`). A player whose camera's masks are missing, or who
is not found in them, goes on with its mask None, as RVM's `Segmenter` hands on a dropped batch."""

import logging
import time

import torch
import torch.nn.functional as F

from modules.camera import CameraMasks
from modules.pose import FrameDict
from modules.utils import Broadcast, DropWarning, PerformanceTimer, Rect, Stage

from ..preprocessing import crop
from .settings import CameraSegmenterSettings
from .guided_filter import guided_filter
from .image import Image, ImageDict, ImageCallback
from .mask_join import Joined, MaskJoin

logger = logging.getLogger(__name__)

FILTER_SCALE: int = 4           # the guided filter's coefficients at 1/4 of the crop's size (TIMING.md)

Item = tuple[FrameDict, crop.CropImageDict] | CameraMasks


def box_theta(box: Rect) -> torch.Tensor:
    """The affine map from a crop's coordinates to the image's, both from -1 to 1 (`F.affine_grid`), of a crop cut at
    `box`, uv on the image."""
    return torch.tensor([[box.width, 0.0, 2.0 * box.x + box.width - 1.0],
                         [0.0, box.height, 2.0 * box.y + box.height - 1.0]], dtype=torch.float32)


class CameraSegmenter:
    """See the module docstring. `crop_size` (width, height) is its crops' size."""

    def __init__(self, settings: CameraSegmenterSettings, crop_size: tuple[int, int]) -> None:
        self.settings: CameraSegmenterSettings = settings
        self.crop_size: tuple[int, int] = crop_size
        self._missing: DropWarning = DropWarning('CameraSegmenter', 'masks missing')
        self._join: MaskJoin = MaskJoin(on_missing=self._missing.add)
        self._stream: torch.cuda.Stream | None = None       # made on the thread
        self._callbacks: Broadcast[[FrameDict, ImageDict]] = Broadcast(name="Camera segmentation mask")
        self._timer = PerformanceTimer(name="Camera segmentation", sample_count=1000, report_interval=100, color='cyan', omit_init=25)
        self._stage: Stage[Item] = Stage('CameraSegmenter', job=self._run, drop=self._dropped, size=None, setup=self._setup)

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def submit(self, poses: FrameDict, crops: crop.CropImageDict) -> None:
        """The poses and their crops on the GPU, keyed by track id (the crop step's image callback); the masks go to
        the callbacks once the camera's are in."""
        if self.settings.enabled:
            self._stage.submit((poses, crops))

    def submit_masks(self, masks: CameraMasks) -> None:
        """A camera's player masks of one frame (its masks callback)."""
        if self.settings.enabled:
            self._stage.submit(masks)

    def add_segmentation_callback(self, callback: ImageCallback) -> None:
        self._callbacks.add_callback(callback)

    def _setup(self) -> None:
        self._stream = torch.cuda.Stream()

    def _run(self, item: Item) -> None:
        joined: list[Joined] = self._join.put_masks(item) if isinstance(item, CameraMasks) else self._join.put_batch(*item)
        for poses, crops, masks in joined:
            self._hand_on(poses, crops, masks)

    def _dropped(self, item: Item) -> None:
        """An item that failed: a batch goes on with its masks None; masks are let go."""
        if not isinstance(item, CameraMasks):
            self._callbacks(item[0], _without_masks(item[0]))

    def _hand_on(self, poses: FrameDict, crops: crop.CropImageDict, masks: dict[int, CameraMasks | None]) -> None:
        results: ImageDict = _without_masks(poses)
        try:
            start: float = time.perf_counter()
            self._segment(poses, crops, masks, results)
            self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)
        except Exception:                   # the batch goes on, its masks None
            logger.exception("CameraSegmenter: a batch failed")
            results = _without_masks(poses)
        self._callbacks(poses, results)

    def _segment(self, poses: FrameDict, crops: crop.CropImageDict, masks: dict[int, CameraMasks | None],
                 results: ImageDict) -> None:
        """Each player's mask into `results`, written: of a player with a crop and a box, found in its camera's masks."""
        assert self._stream is not None
        uploaded: dict[int, torch.Tensor] = {}
        with torch.cuda.stream(self._stream):
            for track_id, pose in poses.items():
                image: crop.Image | None = crops.get(track_id)
                camera: CameraMasks | None = masks.get(pose.cam_id)
                if image is None or image.crop is None or image.box is None or camera is None or camera.image is None \
                        or track_id not in camera.slots:
                    continue
                if image.ready is not None:
                    self._stream.wait_event(image.ready)
                image.crop.record_stream(self._stream)      # read here: not reused before this stream has run
                if pose.cam_id not in uploaded:
                    uploaded[pose.cam_id] = torch.from_numpy(camera.image).to('cuda', non_blocking=True)
                mask: torch.Tensor = self._mask(uploaded[pose.cam_id], track_id, image.crop, image.box)
                results[track_id] = Image(mask=mask, foreground=image.crop * mask, timestamp=pose.timestamp,
                                          box=image.box)
            written: torch.cuda.Event = torch.cuda.Event()
            written.record(self._stream)
        self._stream.synchronize()              # handed on written: its readers are outside the package
        for track_id, result in results.items():
            if result.mask is not None:
                results[track_id] = Image(result.mask, result.foreground, result.timestamp, written, result.box)

    def _mask(self, slots: torch.Tensor, track_id: int, picture: torch.Tensor, box: Rect) -> torch.Tensor:
        """The player's mask (H, W) float16 in [0, 1] at the crop `picture` (3, H, W), cut at `box` from the camera's mask
        of slots, brought up bilinearly, and filtered with the crop as its guide."""
        height, width = picture.shape[1:]
        player: torch.Tensor = (slots == track_id).to(torch.float32)[None, None]
        grid: torch.Tensor = F.affine_grid(box_theta(box)[None].to(player.device), [1, 1, height, width], align_corners=False)
        mask: torch.Tensor = F.grid_sample(player, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        filtered: torch.Tensor = guided_filter(picture[None].to(torch.float32), mask, self.settings.radius,
                                               self.settings.epsilon, FILTER_SCALE)
        return filtered[0, 0].clamp_(0.0, 1.0).to(torch.float16)


def _without_masks(poses: FrameDict) -> ImageDict:
    """Each player's mask None."""
    return {track_id: Image(mask=None, foreground=None, timestamp=pose.timestamp) for track_id, pose in poses.items()}
