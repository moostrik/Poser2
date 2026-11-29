import logging
import time
from typing import Protocol

import torch
import torch.nn.functional as F

from modules.pose import BBox, FrameDict, replace
from modules.settings import BaseSettings, Field
from .crop import AskedCallback, Image, CropImageDict, ImageCallback, SetCallback
from .source import ImageSnapshot
from modules.utils import Broadcast, DropWarning, PerformanceTimer, Rect, Point2f

logger = logging.getLogger(__name__)


class CropExtractorSettings(BaseSettings):
    """One size the crop step cuts: the padding around each box, the output's size, the players and the interval."""
    padding:          Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05,
                                           description="Margin added around the box before cropping (fraction; RTMPose uses 0.25)")
    output_width:     Field[int]   = Field(384, access=Field.INIT)
    output_height:    Field[int]   = Field(512, access=Field.INIT)
    max_players:        Field[int]   = Field(4, min=1, max=16, access=Field.INIT)
    interval:         Field[int]   = Field(1, min=1, max=8, description="Frames from one cut to the next: 1 every frame, 2 every other")
    dropped_players:  Field[int]   = Field(0, access=Field.READ, description="Players past max_players, handed on without a crop")


class CutChoice(Protocol):
    """Which images are cut: what says it of each camera's, in place of an interval (`RecordedPoses`)."""
    def cuts(self, cam_id: int, timestamp: float) -> bool: ...


class CropExtractor:
    """The crop step: every pose's box cut out of the images it is for, at each size it is given, in one pass.

    `process` takes the poses with the uploader's `ImageSnapshot` they are for (from the inference stage) and cuts
    each pose's box from exactly its images, at every size
    (`CropExtractorSettings`: the pose model's, and, where a segmentation runs, its own), from the one image and box.
    Each size's consumers get the poses with their crops (`add_image_callback`): the pose leaves with its crop as its box and the image's capture time as its stamp,
    so its keypoints, box and time all belong to the one image. A producer of poses also gets the capture time of each
    camera cut (`add_set_callback`), which names the set's images with nobody in them too. The crops are queued on the crop stream, not waited
    for: each carries the event recorded after them all, and the models wait on that on their own streams. Readers
    outside the package get them finished (`add_finished_image_callback`): after the other callbacks the crop stream
    is waited for, only when a size that is cut has such a callback.

    A size is cut every `interval`-th process and handed on only then; with a `choice`, the first size is cut for the
    cameras whose image it says, in place of its interval. After the crops, each size's asked callbacks
    hear, per camera in the capture times, its capture time and the poses cut for its image, none with nobody in it:
    None for an image not cut, so a consumer that waits for the results knows none come. An image that is None (an upload or a
    set dropped before) is cut from nothing: its poses go on with their crops None, and the models hand them on
    without results.

    All tensors are float16 RGB CHW [0, 1].
    """

    def __init__(self, settings: CropExtractorSettings, *more: CropExtractorSettings, choice: CutChoice | None = None) -> None:
        self.settings: CropExtractorSettings = settings
        self._choice: CutChoice | None = choice
        self._sizes: tuple[CropExtractorSettings, ...] = (settings, *more)
        self._processed: int = 0                        # the processes taken, for each size's `interval`
        self._cut_warning: DropWarning = DropWarning("Crop: players past max_players")
        # each size's callbacks, by the size's id
        self._callbacks: dict[int, Broadcast[[FrameDict, CropImageDict]]] = {
            id(size): Broadcast(name="crop") for size in self._sizes}
        self._set_callbacks: dict[int, Broadcast[[FrameDict, CropImageDict, dict[int, float]]]] = {
            id(size): Broadcast(name="crop set") for size in self._sizes}
        self._asked_callbacks: dict[int, Broadcast[[float, int, FrameDict | None]]] = {
            id(size): Broadcast(name="crop asked") for size in self._sizes}
        self._finished_callbacks: dict[int, Broadcast[[FrameDict, CropImageDict]]] = {
            id(size): Broadcast(name="finished crop") for size in self._sizes}
        self._stream: torch.cuda.Stream = torch.cuda.Stream()
        self._finish_timer: PerformanceTimer = PerformanceTimer(name="Wait crops finished")

    def add_image_callback(self, callback: ImageCallback, size: CropExtractorSettings | None = None) -> None:
        """The poses with their crops at `size` (one of the settings this was made with; the first by default), as
        soon as they are cut."""
        key: int = self._key(size)
        self._callbacks[key].add_callback(callback)

    def add_set_callback(self, callback: SetCallback, size: CropExtractorSettings | None = None) -> None:
        """The poses with their crops at `size` (the first by default) and the capture time of each camera cut, as soon
        as they are cut."""
        key: int = self._key(size)
        self._set_callbacks[key].add_callback(callback)

    def add_finished_image_callback(self, callback: ImageCallback, size: CropExtractorSettings | None = None) -> None:
        """The poses with their crops at `size` (the first by default), written: after the other callbacks, once the
        crop stream has run."""
        key: int = self._key(size)
        self._finished_callbacks[key].add_callback(callback)

    def add_asked_callback(self, callback: AskedCallback, size: CropExtractorSettings | None = None) -> None:
        """Per camera in each process, its capture time and the poses cut for its image at `size` (the first by
        default), None when it was not cut; after the image callbacks."""
        key: int = self._key(size)
        self._asked_callbacks[key].add_callback(callback)

    def _key(self, size: CropExtractorSettings | None) -> int:
        key: int = id(size if size is not None else self.settings)
        if key not in self._callbacks:
            raise ValueError("CropExtractor: no crops at that size; it cuts the sizes it was made with")
        return key

    def process(self, frames: FrameDict, snapshot: ImageSnapshot) -> None:
        """Cut the poses' boxes from the snapshot's images at every size whose turn it is and hand each size's crops
        on, then tell each size's asked callbacks, on the caller's thread and without waiting for the GPU unless a
        finished callback is due."""
        current, timestamps, ready = snapshot
        cams: dict[int, set[int]] = self._due(timestamps)
        due: list[CropExtractorSettings] = [size for size in self._sizes if cams[id(size)]]
        crops_ready: torch.cuda.Event = torch.cuda.Event()      # recorded after the last crop, before anyone reads one
        cut: dict[int, tuple[FrameDict, CropImageDict]] = {}
        if due:
            with torch.cuda.stream(self._stream):
                if ready is not None:
                    self._stream.wait_event(ready)
                for image in current.values():
                    if image is not None:
                        image.record_stream(self._stream)       # read here: not reused before this stream has run
                for size in due:
                    chosen: FrameDict = {track_id: pose for track_id, pose in frames.items() if pose.cam_id in cams[id(size)]}
                    cut[id(size)] = self._cut(size, chosen, current, timestamps, crops_ready)
                crops_ready.record(self._stream)

        for size in due:
            cropped, crops = cut[id(size)]
            self._callbacks[id(size)](cropped, crops)
            self._set_callbacks[id(size)](cropped, crops, {cam_id: timestamps[cam_id] for cam_id in cams[id(size)]})
        self._tell_asked(timestamps, cams, cut)

        finished: list[int] = [id(size) for size in due if self._finished_callbacks[id(size)]]
        if finished:
            start: float = time.perf_counter()
            self._stream.synchronize()
            self._finish_timer.add_time((time.perf_counter() - start) * 1000.0, report=False)
        for key in finished:
            cropped, crops = cut[key]
            self._finished_callbacks[key](cropped, crops)

    def _due(self, timestamps: dict[int, float]) -> dict[int, set[int]]:
        """The cameras each size is cut for, by the size's id: all when its turn comes by its `interval`, counting this
        set, or the ones the choice says."""
        due: dict[int, set[int]] = {id(size): set(timestamps) if self._processed % size.interval == 0 else set()
                                    for size in self._sizes}
        if self._choice is not None:
            due[id(self.settings)] = {cam_id for cam_id, timestamp in timestamps.items()
                                      if self._choice.cuts(cam_id, timestamp)}
        self._processed += 1
        return due

    def _tell_asked(self, timestamps: dict[int, float], cams: dict[int, set[int]],
                    cut: dict[int, tuple[FrameDict, CropImageDict]]) -> None:
        """Each size's asked callbacks, per camera of the set: the poses cut for its image, None for one not cut."""
        for size in self._sizes:
            for cam_id, timestamp in timestamps.items():
                cam_asked: FrameDict | None = None
                if cam_id in cams[id(size)]:
                    cam_asked = {track_id: pose for track_id, pose in cut[id(size)][0].items() if pose.cam_id == cam_id}
                self._asked_callbacks[id(size)](timestamp, cam_id, cam_asked)

    def _cut(self, size: CropExtractorSettings, frames: FrameDict, current: dict[int, torch.Tensor | None],
             timestamps: dict[int, float], crops_ready: torch.cuda.Event) -> tuple[FrameDict, CropImageDict]:
        """One size's crops of every pose, queued on the crop stream; a pose whose image is None (dropped before), whose
        box is NaN (its last detection past `detection_timeout`) or that comes past the size's `max_players` (counted)
        goes on with its crop None, stamped with its image's capture time."""
        cropped: FrameDict = {}
        crops: CropImageDict = {}
        zoom: float = 1.0 + size.padding     # read once, so every pose of this set is cut with the same padding
        for track_id, pose in frames.items():
            cam_id = pose.cam_id
            if cam_id not in current:
                continue
            try:
                image = current[cam_id]
                past: bool = sum(1 for c in crops.values() if c.crop is not None) >= size.max_players
                if past:
                    size.dropped_players += 1
                    self._cut_warning.add()
                if image is None or past or pose[BBox].valid_count < len(BBox.enum()):
                    cropped[track_id] = replace(pose, {}, timestamps.get(cam_id, pose.timestamp))
                    crops[track_id] = Image(crop=None)
                    continue
                height, width = image.shape[1:3]
                roi = self._roi(size, pose[BBox].to_rect().zoom(zoom), width, height)
                crop = self._crop(size, image, roi)
                box = roi.scale(Point2f(1.0 / width, 1.0 / height))
                cropped[track_id] = replace(pose, {BBox: BBox.from_rect(box)}, timestamps.get(cam_id, pose.timestamp))
                crops[track_id] = Image(crop=crop, ready=crops_ready, box=box)
            except Exception:
                logger.exception(f"Error processing pose {track_id}")
        if timestamps:
            self._cut_warning.warn(max(timestamps.values()))     # paced by the images' capture time
        return cropped, crops

    @staticmethod
    def _roi(size: CropExtractorSettings, box: Rect, width: int, height: int) -> Rect:
        roi = box.denormalized(Rect(0.0, 0.0, float(width), float(height)))
        return Rect(0, 0, size.output_width, size.output_height).aspect_fill(roi)

    @staticmethod
    def _crop(size: CropExtractorSettings, src: torch.Tensor, roi: Rect) -> torch.Tensor:
        src_h, src_w = src.shape[1:3]
        x1 = max(0, int(roi.x))
        y1 = max(0, int(roi.y))
        x2 = min(src_w, int(roi.x + roi.width))
        y2 = min(src_h, int(roi.y + roi.height))
        if x1 >= x2 or y1 >= y2:
            return torch.zeros((3, size.output_height, size.output_width), device='cuda', dtype=torch.float16)

        crop = src[:, y1:y2, x1:x2]
        pad_left = max(0, -int(roi.x))
        pad_right = max(0, int(roi.x + roi.width) - src_w)
        pad_top = max(0, -int(roi.y))
        pad_bottom = max(0, int(roi.y + roi.height) - src_h)
        if pad_left or pad_right or pad_top or pad_bottom:
            crop = F.pad(crop, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)

        if crop.shape[1] != size.output_height or crop.shape[2] != size.output_width:
            crop = F.interpolate(crop.unsqueeze(0), size=(size.output_height, size.output_width), mode='bilinear',
                                 align_corners=False, antialias=True).squeeze(0)
        return crop
