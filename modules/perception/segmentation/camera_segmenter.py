"""CameraSegmenter: the segmentation of a camera that finds its players' masks itself (PERCEPTION.md, *The camera's
masks*): each crop batch of the segmentation's crops (`submit`, the crop step's image callback) is joined with the
camera's masks of its images (`submit_masks`, a camera's masks callback, `MaskJoin`), and each player's mask is cut
at the crop's box, brought to the crop's size and its edge moved onto the picture's by a guided filter, the color
crop its guide; on its own thread and CUDA stream (`utils.Stage`), its kernels captured as one CUDA graph
(`MaskGraph`). Its inbox holds at most `WAITING` crop batches and `WAITING` masks of each camera; beyond that the
oldest is dropped and counted, a dropped batch joined as one without crops, so it goes on in its place. A player
whose camera's masks are missing, or who is not found in them, goes on with its mask None, as RVM's `PersonSegmenter`
hands on a dropped batch."""

import logging
import time
from collections.abc import Hashable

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
WAITING: int = 2                # crop batches, and masks per camera, waiting for the thread; beyond that the oldest is dropped and counted

Item = tuple[FrameDict, crop.CropImageDict] | CameraMasks


def item_key(item: Item) -> Hashable:
    """An item's room in the inbox: a camera's masks each camera's own, the crop batches one."""
    return item.cam_id if isinstance(item, CameraMasks) else 'batches'


def box_theta(box: Rect) -> torch.Tensor:
    """The affine map from a crop's coordinates to the image's, both from -1 to 1 (`F.affine_grid`), of a crop cut at
    `box`, uv on the image: (1, 2, 3)."""
    return torch.tensor([[[box.width, 0.0, 2.0 * box.x + box.width - 1.0],
                          [0.0, box.height, 2.0 * box.y + box.height - 1.0]]], dtype=torch.float32)


def player_mask(slots: torch.Tensor, track_id: torch.Tensor, theta: torch.Tensor, picture: torch.Tensor, radius: int,
                epsilon: float) -> torch.Tensor:
    """The mask (H, W) float16 in [0, 1] of the player `track_id` (a 0-d tensor) at the crop `picture` (3, H, W), cut at
    `theta` (`box_theta`) from the camera's mask of `slots`, brought up bilinearly, and filtered with the crop as its
    guide."""
    height, width = picture.shape[1:]
    player: torch.Tensor = (slots == track_id).to(torch.float32)[None, None]
    grid: torch.Tensor = F.affine_grid(theta, [1, 1, height, width], align_corners=False)
    mask: torch.Tensor = F.grid_sample(player, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    filtered: torch.Tensor = guided_filter(picture[None].to(torch.float32), mask, radius, epsilon, FILTER_SCALE)
    return filtered[0, 0].clamp(0.0, 1.0).to(torch.float16)


class MaskGraph:
    """`player_mask` captured as a CUDA graph on `stream` for one size of the camera's mask and of the crop, one radius
    and one epsilon: its inputs are copied into its buffers and it runs as one launch, where its kernels launched one by
    one wait on the other threads between them (TIMING.md)."""

    def __init__(self, slots_shape: tuple[int, ...], picture_shape: tuple[int, ...], radius: int, epsilon: float,
                 stream: torch.cuda.Stream) -> None:
        self.key: tuple = (slots_shape, picture_shape, radius, epsilon)
        with torch.cuda.stream(stream):
            self._slots: torch.Tensor = torch.zeros(slots_shape, dtype=torch.uint8, device='cuda')
            self._track_id: torch.Tensor = torch.zeros((), dtype=torch.uint8, device='cuda')
            self._theta: torch.Tensor = box_theta(Rect(0.0, 0.0, 1.0, 1.0)).cuda()
            self._picture: torch.Tensor = torch.zeros(picture_shape, dtype=torch.float16, device='cuda')
            for _ in range(3):              # its kernels chosen before the capture
                player_mask(self._slots, self._track_id, self._theta, self._picture, radius, epsilon)
        stream.synchronize()
        self._graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream, capture_error_mode='thread_local'):     # the other threads go on
            self._mask: torch.Tensor = player_mask(self._slots, self._track_id, self._theta, self._picture, radius, epsilon)

    def run(self, slots: torch.Tensor, track_id: int, theta: torch.Tensor, picture: torch.Tensor) -> torch.Tensor:
        """The player's mask, a tensor of its own, on the current stream (the capture's)."""
        self._slots.copy_(slots)
        self._track_id.fill_(track_id)
        self._theta.copy_(theta, non_blocking=True)
        self._picture.copy_(picture)
        self._graph.replay()
        return self._mask.clone()


class CameraSegmenter:
    """See the module docstring. `crop_size` (width, height) is its crops' size, `mask_size` (width, height) the
    camera's masks'; its graph is captured at both in its thread's setup, so the first masks do not wait for it."""

    def __init__(self, settings: CameraSegmenterSettings, crop_size: tuple[int, int], mask_size: tuple[int, int]) -> None:
        self.settings: CameraSegmenterSettings = settings
        self.crop_size: tuple[int, int] = crop_size
        self.mask_size: tuple[int, int] = mask_size
        self._missing: DropWarning = DropWarning('CameraSegmenter', 'masks missing')
        self._join: MaskJoin = MaskJoin(on_missing=self._missing.add)
        self._stream: torch.cuda.Stream | None = None       # made on the thread
        self._graph: MaskGraph | None = None                # captured on the thread for the sizes and settings in use
        self._callbacks: Broadcast[[FrameDict, ImageDict]] = Broadcast(name="Camera segmentation mask")
        self._timer = PerformanceTimer(name="Camera segmentation", sample_count=1000, report_interval=100, color='cyan', omit_init=25)
        self._stage: Stage[Item] = Stage('CameraSegmenter', job=self._run, drop=self._dropped, key=item_key,
                                             size=WAITING, setup=self._setup)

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
        (mask_width, mask_height), (crop_width, crop_height) = self.mask_size, self.crop_size
        self._graph = MaskGraph((mask_height, mask_width), (3, crop_height, crop_width), self.settings.radius,
                                self.settings.epsilon, self._stream)

    def _run(self, item: Item) -> None:
        joined: list[Joined] = self._join.put_masks(item) if isinstance(item, CameraMasks) else self._join.put_batch(*item)
        for poses, crops, masks in joined:
            self._hand_on(poses, crops, masks)

    def _dropped(self, item: Item) -> None:
        """An item dropped or failed: a batch is joined without its crops, so it goes on in its place with its masks
        None; masks are let go."""
        if not isinstance(item, CameraMasks):
            self._run((item[0], {}))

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
                mask: torch.Tensor = self._mask(uploaded[pose.cam_id], track_id, image.crop, box_theta(image.box))
                results[track_id] = Image(mask=mask, foreground=image.crop * mask, timestamp=pose.timestamp,
                                          box=image.box)
            written: torch.cuda.Event = torch.cuda.Event()
            written.record(self._stream)
        self._stream.synchronize()              # handed on written: its readers are outside the package
        for track_id, result in results.items():
            if result.mask is not None:
                results[track_id] = Image(result.mask, result.foreground, result.timestamp, written, result.box)

    def _mask(self, slots: torch.Tensor, track_id: int, picture: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """The player's mask (`player_mask`) through the graph, captured anew when a size or a setting changed."""
        assert self._stream is not None
        radius, epsilon = self.settings.radius, self.settings.epsilon
        if self._graph is None or self._graph.key != (tuple(slots.shape), tuple(picture.shape), radius, epsilon):
            self._graph = MaskGraph(tuple(slots.shape), tuple(picture.shape), radius, epsilon, self._stream)
        return self._graph.run(slots, track_id, theta, picture)


def _without_masks(poses: FrameDict) -> ImageDict:
    """Each player's mask None."""
    return {track_id: Image(mask=None, foreground=None, timestamp=pose.timestamp) for track_id, pose in poses.items()}
