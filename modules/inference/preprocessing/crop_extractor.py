import logging
import time
from collections.abc import Mapping
from threading import Lock
from typing import Protocol

import torch
import torch.nn.functional as F

from modules.pose import BBox, FrameDict, Points2D, pose_box, replace
from modules.settings import BaseSettings, Field
from .crop import AskedCallback, Image, CropImageDict, ImageCallback, SetCallback
from .source import ImageSnapshot
from modules.utils import Broadcast, DropWarning, PerformanceTimer, Rect, Point2f

logger = logging.getLogger(__name__)


class CropExtractorSettings(BaseSettings):
    """One crop the crop step cuts: the padding around each box, the players and the interval."""
    padding:          Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05,
                                           description="Margin added around the box before cropping (fraction; RTMPose uses 0.25)")
    max_players:        Field[int]   = Field(4, min=1, max=16, access=Field.INIT)
    interval:         Field[int]   = Field(1, min=1, max=8, description="Frames from one cut to the next: 1 every frame, 2 every other")
    dropped_players:  Field[int]   = Field(0, access=Field.READ, description="Players past max_players, handed on without a crop")


class CutChoice(Protocol):
    """Which images are cut: what says it of each camera's, in place of an interval (`RecordedPoses`)."""
    def cuts(self, cam_id: int, timestamp: float) -> bool: ...


class CropExtractor:
    """The crop step: every pose's box cut out of the images it is for, as each crop it is given, in one pass.

    A crop is its settings and its size, the width and height of the model it is for: the pose model's first, and,
    where a segmentation runs, its own. The settings object is the key its callbacks are registered by.

    `process` takes the poses with the uploader's `ImageSnapshot` they are for (from the inference stage) and cuts
    each pose's box from exactly its images, at every crop's size, from the one image and box.
    Each crop's consumers get the poses with their crops (`add_image_callback`): the pose leaves with its crop as its box and the image's capture time as its stamp,
    so its keypoints, box and time all belong to the one image. A producer of poses also gets the capture time of each
    camera cut (`add_set_callback`), which names the set's images with nobody in them too. The crops are queued on the crop stream, not waited
    for: each carries the event recorded after them all, and the models wait on that on their own streams. Readers
    outside the package get them finished (`add_finished_image_callback`): after the other callbacks the crop stream
    is waited for, only when a crop that is cut has such a callback.

    A crop is cut every `interval`-th set, by its caller's count, and handed on only then; with a `choice`, the first
    is cut for the cameras whose image it says, in place of its interval. After the crops, each one's asked callbacks
    hear, per camera in the capture times, its capture time and the poses cut for its image, none with nobody in it:
    None for an image not cut, so a consumer that waits for the results knows none come. An image that is None (an upload or a
    set dropped before) is cut from nothing: its poses go on with their crops None, and the models hand them on
    without results.

    The first crop of a player the tracker has lost is cut around all the points of the player's last pose
    (`set_last_poses`), where its producer hands them back here.

    All tensors are float16 RGB CHW [0, 1].
    """

    def __init__(self, *crops: tuple[CropExtractorSettings, int, int], choice: CutChoice | None = None) -> None:
        """`crops`: each crop's settings, width and height, the pose model's first; with none it cuts nothing."""
        self.settings: CropExtractorSettings | None = crops[0][0] if crops else None
        self._choice: CutChoice | None = choice
        self._crops: tuple[tuple[CropExtractorSettings, int, int], ...] = crops
        self._cut_warning: DropWarning = DropWarning('CropExtractor', 'players past max_players')
        # each crop's callbacks, by its settings' id
        self._callbacks: dict[int, Broadcast[[FrameDict, CropImageDict]]] = {
            id(settings): Broadcast(name="crop") for settings, _, _ in crops}
        self._set_callbacks: dict[int, Broadcast[[FrameDict, CropImageDict, dict[int, float]]]] = {
            id(settings): Broadcast(name="crop set") for settings, _, _ in crops}
        self._asked_callbacks: dict[int, Broadcast[[float, int, FrameDict | None]]] = {
            id(settings): Broadcast(name="crop asked") for settings, _, _ in crops}
        self._finished_callbacks: dict[int, Broadcast[[FrameDict, CropImageDict]]] = {
            id(settings): Broadcast(name="finished crop") for settings, _, _ in crops}
        self._lock: Lock = Lock()
        self._last_poses: dict[int, tuple[float, Rect]] = {}    # each player's last pose: its capture and its box, under the lock
        self._stream: torch.cuda.Stream = torch.cuda.Stream()
        self._finish_timer: PerformanceTimer = PerformanceTimer(name="Wait crops finished")

    def add_image_callback(self, callback: ImageCallback, settings: CropExtractorSettings | None = None) -> None:
        """The poses with the crops of `settings` (one of those this was made with; the first by default), as soon as
        they are cut."""
        key: int = self._key(settings)
        self._callbacks[key].add_callback(callback)

    def add_set_callback(self, callback: SetCallback, settings: CropExtractorSettings | None = None) -> None:
        """The poses with the crops of `settings` (the first by default) and the capture time of each camera cut, as
        soon as they are cut."""
        key: int = self._key(settings)
        self._set_callbacks[key].add_callback(callback)

    def add_finished_image_callback(self, callback: ImageCallback, settings: CropExtractorSettings | None = None) -> None:
        """The poses with the crops of `settings` (the first by default), written: after the other callbacks, once the
        crop stream has run."""
        key: int = self._key(settings)
        self._finished_callbacks[key].add_callback(callback)

    def add_asked_callback(self, callback: AskedCallback, settings: CropExtractorSettings | None = None) -> None:
        """Per camera in each process, its capture time and the poses cut for its image by `settings` (the first by
        default), None when it was not cut; after the image callbacks."""
        key: int = self._key(settings)
        self._asked_callbacks[key].add_callback(callback)

    def _key(self, settings: CropExtractorSettings | None) -> int:
        key: int = id(settings if settings is not None else self.settings)
        if key not in self._callbacks:
            raise ValueError("CropExtractor: no crops by these settings; it cuts the ones it was made with")
        return key

    def set_last_poses(self, poses: FrameDict, _timestamps: dict[int, float]) -> None:
        """The producer's poses (its pose set callback), kept for the players the tracker loses: the box around each
        one's points; a pose without points changes nothing."""
        boxes: dict[int, tuple[float, Rect]] = {}
        for track_id, pose in poses.items():
            points = pose[Points2D].to_image(pose[BBox].to_rect())
            box = pose_box([(x, y, score) for (x, y), score in zip(points.values.tolist(), points.scores.tolist())])
            if box is not None:
                boxes[track_id] = pose.timestamp, Rect(box[0], box[1], box[2] - box[0], box[3] - box[1])
        with self._lock:
            self._last_poses.update(boxes)

    def process(self, frames: FrameDict, snapshot: ImageSnapshot, lost: Mapping[int, float] | None = None,
                index: int = 0) -> None:
        """Cut the poses' boxes from the snapshot's images, every crop whose turn it is, and hand each one's crops
        on, then tell each one's asked callbacks, on the caller's thread and without waiting for the GPU unless a
        finished callback is due. `lost`: the birth of each player the tracker has lost, by track_id.
        `index`: the set's number in its caller's count; every crop is cut at 0."""
        current, timestamps, ready = snapshot
        cams: dict[int, set[int]] = self._due(timestamps, index)
        due: list[tuple[CropExtractorSettings, int, int]] = [c for c in self._crops if cams[id(c[0])]]
        crops_ready: torch.cuda.Event = torch.cuda.Event()      # recorded after the last crop, before anyone reads one
        cut: dict[int, tuple[FrameDict, CropImageDict]] = {}
        pose_boxes: dict[int, Rect] = self._pose_boxes(lost or {})
        if due:
            with torch.cuda.stream(self._stream):
                if ready is not None:
                    self._stream.wait_event(ready)
                for image in current.values():
                    if image is not None:
                        image.record_stream(self._stream)       # read here: not reused before this stream has run
                for settings, width, height in due:
                    chosen: FrameDict = {track_id: pose for track_id, pose in frames.items() if pose.cam_id in cams[id(settings)]}
                    boxes: dict[int, Rect] = pose_boxes if settings is self.settings else {}
                    cut[id(settings)] = self._cut(settings, width, height, chosen, boxes, current, timestamps, crops_ready)
                crops_ready.record(self._stream)

        for settings, _, _ in due:
            key: int = id(settings)
            cropped, crops = cut[key]
            self._callbacks[key](cropped, crops)
            self._set_callbacks[key](cropped, crops, {cam_id: timestamps[cam_id] for cam_id in cams[key]})
        self._tell_asked(timestamps, cams, cut)

        finished: list[int] = [id(settings) for settings, _, _ in due if self._finished_callbacks[id(settings)]]
        if finished:
            written: bool = self._finish()
            for key in finished:
                cropped, crops = cut[key]
                self._finished_callbacks[key](cropped, crops if written else {track_id: Image(crop=None) for track_id in crops})

    def _finish(self) -> bool:
        """The caller's thread waits for the crop stream: whether what it queued is written."""
        start: float = time.perf_counter()
        try:
            self._stream.synchronize()
        except Exception:
            logger.exception("CropExtractor: the wait for its stream failed")
            return False
        self._finish_timer.add_time((time.perf_counter() - start) * 1000.0, report=False)
        return True

    def _pose_boxes(self, lost: Mapping[int, float]) -> dict[int, Rect]:
        """The box of each lost player's last pose, where it is the player's own: not from before the player's birth."""
        with self._lock:
            kept: dict[int, tuple[float, Rect]] = {track_id: self._last_poses[track_id] for track_id in lost if track_id in self._last_poses}
        return {track_id: box for track_id, (timestamp, box) in kept.items() if timestamp >= lost[track_id]}

    def _due(self, timestamps: dict[int, float], index: int) -> dict[int, set[int]]:
        """The cameras each crop is cut for, by its settings' id: all when set `index` is its turn by its
        `interval`, or the ones the choice says."""
        due: dict[int, set[int]] = {id(settings): set(timestamps) if index % settings.interval == 0 else set()
                                    for settings, _, _ in self._crops}
        if self._choice is not None and self.settings is not None:
            due[id(self.settings)] = {cam_id for cam_id, timestamp in timestamps.items()
                                      if self._choice.cuts(cam_id, timestamp)}
        return due

    def _tell_asked(self, timestamps: dict[int, float], cams: dict[int, set[int]],
                    cut: dict[int, tuple[FrameDict, CropImageDict]]) -> None:
        """Each crop's asked callbacks, per camera of the set: the poses cut for its image, None for one not cut."""
        for settings, _, _ in self._crops:
            for cam_id, timestamp in timestamps.items():
                cam_asked: FrameDict | None = None
                if cam_id in cams[id(settings)]:
                    cam_asked = {track_id: pose for track_id, pose in cut[id(settings)][0].items() if pose.cam_id == cam_id}
                self._asked_callbacks[id(settings)](timestamp, cam_id, cam_asked)

    def _cut(self, settings: CropExtractorSettings, width: int, height: int, frames: FrameDict, boxes: dict[int, Rect],
             current: dict[int, torch.Tensor | None], timestamps: dict[int, float],
             crops_ready: torch.cuda.Event) -> tuple[FrameDict, CropImageDict]:
        """One crop of every pose, `width` x `height`, around its box in `boxes`, else its own, queued on the crop stream; a pose whose image is None (dropped
        before), whose box is NaN (an expired player, `Inference.frames`) or that comes past `max_players`
        (counted) goes on with its crop None, stamped with its image's capture time."""
        cropped: FrameDict = {}
        crops: CropImageDict = {}
        zoom: float = 1.0 + settings.padding     # read once, so every pose of this set is cut with the same padding
        for track_id, pose in frames.items():
            cam_id = pose.cam_id
            if cam_id not in current:
                continue
            try:
                image = current[cam_id]
                past: bool = sum(1 for c in crops.values() if c.crop is not None) >= settings.max_players
                if past:
                    settings.dropped_players += 1
                    self._cut_warning.add()
                if image is None or past or pose[BBox].valid_count < len(BBox.enum()):
                    cropped[track_id] = replace(pose, {}, timestamps.get(cam_id, pose.timestamp))
                    crops[track_id] = Image(crop=None)
                    continue
                image_height, image_width = image.shape[1:3]
                around: Rect = boxes[track_id] if track_id in boxes else pose[BBox].to_rect()
                roi = self._roi(width, height, around.zoom(zoom), image_width, image_height)
                crop = self._crop(width, height, image, roi)
                box = roi.scale(Point2f(1.0 / image_width, 1.0 / image_height))
                cropped[track_id] = replace(pose, {BBox: BBox.from_rect(box)}, timestamps.get(cam_id, pose.timestamp))
                crops[track_id] = Image(crop=crop, ready=crops_ready, box=box)
            except Exception:
                logger.exception(f"Error processing pose {track_id}")
        if timestamps:
            self._cut_warning.warn(max(timestamps.values()))     # paced by the images' capture time
        return cropped, crops

    @staticmethod
    def _roi(width: int, height: int, box: Rect, image_width: int, image_height: int) -> Rect:
        roi = box.denormalized(Rect(0.0, 0.0, float(image_width), float(image_height)))
        return Rect(0, 0, width, height).aspect_fill(roi)

    @staticmethod
    def _crop(width: int, height: int, src: torch.Tensor, roi: Rect) -> torch.Tensor:
        src_h, src_w = src.shape[1:3]
        x1 = max(0, int(roi.x))
        y1 = max(0, int(roi.y))
        x2 = min(src_w, int(roi.x + roi.width))
        y2 = min(src_h, int(roi.y + roi.height))
        if x1 >= x2 or y1 >= y2:
            return torch.zeros((3, height, width), device='cuda', dtype=torch.float16)

        crop = src[:, y1:y2, x1:x2]
        pad_left = max(0, -int(roi.x))
        pad_right = max(0, int(roi.x + roi.width) - src_w)
        pad_top = max(0, -int(roi.y))
        pad_bottom = max(0, int(roi.y + roi.height) - src_h)
        if pad_left or pad_right or pad_top or pad_bottom:
            crop = F.pad(crop, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)

        if crop.shape[1] != height or crop.shape[2] != width:
            crop = F.interpolate(crop.unsqueeze(0), size=(height, width), mode='bilinear',
                                 align_corners=False, antialias=True).squeeze(0)
        return crop
