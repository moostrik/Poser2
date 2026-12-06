import logging
import time
from collections.abc import Mapping
from threading import Lock

import torch
import torch.nn.functional as F

from modules.pose import BBox, FrameDict, Points2D, pose_box, replace
from .crop import Crop, CropImageDict, CropSettings, Image, SetCallback
from .upload import ImageSnapshot
from modules.utils import Broadcast, DropWarning, PerformanceTimer, Rect, Point2f

logger = logging.getLogger(__name__)


class CropStep:
    """The crop step: every pose's box cut out of the images it is for, as each crop it is given, in one pass.

    A `Crop` is cut for each model: the pose model's first, and, where a segmentation runs, its own. A crop's settings
    are the key its callbacks are registered by.

    `process` takes the poses with the uploader's `ImageSnapshot` they are for (from the perception stage) and cuts
    each pose's box from exactly its images, at every crop's size, from the one image and box.
    Each crop's consumers get every set (`add_set_callback`), with the capture time of each camera in it: the poses with
    their crops, none for an image with nobody in it, or None off its model's turn, so a model answers every image. A
    pose leaves with its crop as its box and the image's capture time as its stamp, so its keypoints, box and time all
    belong to the one image. A crop is cut for the sets of its model's turn, by its caller's count. The crops are queued on the crop stream, not waited
    for: each carries the event recorded after them all, and the models wait on that on their own streams. Readers
    outside the package get every set with its crops finished (`add_finished_set_callback`): after the other callbacks
    the crop stream is waited for, only when a crop that is cut has such a callback.

    An image that is None (an upload or a set dropped before) is cut from nothing: its poses go on with their crops
    None, and the models hand them on without results. So do the players past a model's largest batch, counted for each
    crop, so no crop is cut that its model would not run.

    The first crop of a player the tracker has lost is cut around all the points of the player's last pose
    (`set_last_poses`), where its producer hands them back here.

    All tensors are float16 RGB CHW [0, 1].
    """

    def __init__(self, *crops: Crop, max_players: int) -> None:
        """`crops`: each model's crop, the pose model's first; with none it cuts nothing.
        `max_players`: the players a crop cuts at most; a model's crop no more than its largest batch."""
        self.max_players: int = max_players
        self.settings: CropSettings | None = crops[0].settings if crops else None
        self._crops: tuple[Crop, ...] = crops
        # each crop's players at most, and the count of those it leaves out
        self._limits: dict[Crop, int] = {c: min(max_players, c.model.max_batch) if c.model is not None else max_players for c in crops}
        self._cut_warnings: dict[Crop, DropWarning] = {c: DropWarning('CropStep', _reason(c, self._limits[c]))
                                                       for c in crops}
        self._set_callbacks: dict[Crop, Broadcast[[FrameDict | None, CropImageDict, dict[int, float]]]] = {
            c: Broadcast(name="crop set") for c in crops}
        self._finished_callbacks: dict[Crop, Broadcast[[FrameDict | None, CropImageDict, dict[int, float]]]] = {
            c: Broadcast(name="finished crop set") for c in crops}
        self._lock: Lock = Lock()
        self._last_poses: dict[int, tuple[float, Rect]] = {}    # each player's last pose: its capture and its box, under the lock
        self._stream: torch.cuda.Stream = torch.cuda.Stream()
        self._finish_timer: PerformanceTimer = PerformanceTimer(name="Wait crops finished")

    def add_set_callback(self, callback: SetCallback, settings: CropSettings | None = None) -> None:
        """Every set: the poses with the crops of `settings` (one of those this was made with; the first by default),
        None off its model's turn, and the capture time of each camera of the set, as soon as they are cut."""
        self._set_callbacks[self._key(settings)].add_callback(callback)

    def add_finished_set_callback(self, callback: SetCallback, settings: CropSettings | None = None) -> None:
        """Every set as `add_set_callback` hands it on, its crops written: after the other callbacks, once the crop
        stream has run."""
        self._finished_callbacks[self._key(settings)].add_callback(callback)

    def _key(self, settings: CropSettings | None) -> Crop:
        """The crop cut by `settings`, the first by default: the key of its callbacks."""
        wanted: CropSettings | None = settings if settings is not None else self.settings
        for c in self._crops:
            if c.settings is wanted:
                return c
        raise ValueError("CropStep: no crops by these settings; it cuts the ones it was made with")

    def set_last_poses(self, poses: FrameDict | None, _timestamps: dict[int, float]) -> None:
        """The producer's poses (its pose set callback), kept for the players the tracker loses: the box around each
        one's points; a pose without points, or a set not run, changes nothing."""
        if poses is None:
            return
        boxes: dict[int, tuple[float, Rect]] = {}
        for track_id, pose in poses.items():
            points = pose[Points2D].to_image(pose[BBox].to_rect())
            box = pose_box([(x, y, score) for (x, y), score in zip(points.values.tolist(), points.scores.tolist())])
            if box is not None:
                boxes[track_id] = pose.timestamp, Rect(box[0], box[1], box[2] - box[0], box[3] - box[1])
        with self._lock:
            self._last_poses.update(boxes)

    def process(self, frames: FrameDict, snapshot: ImageSnapshot, lost: Mapping[int, float] | None = None,
                index: int = 0, births: Mapping[int, float] | None = None) -> None:
        """Cut the poses' boxes from the snapshot's images, every crop whose model's turn it is, and hand every crop's
        set on, on the caller's thread and without waiting for the GPU unless a finished callback has crops cut. `lost`: the birth of each player the tracker has lost, by track_id.
        `index`: the set's number in its caller's count. `births`: each player's birth, by track_id, which its crops
        carry."""
        current, timestamps, ready = snapshot
        due: list[Crop] = [c for c in self._crops if c.model is None or c.model.is_due(index)] if timestamps else []
        crops_ready: torch.cuda.Event = torch.cuda.Event()      # recorded after the last crop, before anyone reads one
        cut: dict[Crop, tuple[FrameDict, CropImageDict]] = {}
        pose_boxes: dict[int, Rect] = self._pose_boxes(lost or {})
        if due:
            with torch.cuda.stream(self._stream):
                if ready is not None:
                    self._stream.wait_event(ready)
                for image in current.values():
                    if image is not None:
                        image.record_stream(self._stream)       # read here: not reused before this stream has run
                chosen: FrameDict = {track_id: pose for track_id, pose in frames.items() if pose.cam_id in timestamps}
                for c in due:
                    boxes: dict[int, Rect] = pose_boxes if c.settings is self.settings else {}
                    cut[c] = self._cut(c, chosen, boxes, births or {}, current, timestamps, crops_ready)
                crops_ready.record(self._stream)

        for c in self._crops:
            cropped, crops = cut.get(c, (None, {}))
            self._set_callbacks[c](cropped, crops, timestamps)

        if any(self._finished_callbacks[c] for c in due):
            written: bool = self._finish()
            if not written:
                cut = {c: (cropped, {track_id: Image(crop=None) for track_id in crops}) for c, (cropped, crops) in cut.items()}
        for c in self._crops:
            cropped, crops = cut.get(c, (None, {}))
            self._finished_callbacks[c](cropped, crops, timestamps)

    def _finish(self) -> bool:
        """The caller's thread waits for the crop stream: whether what it queued is written."""
        start: float = time.perf_counter()
        try:
            self._stream.synchronize()
        except Exception:
            logger.exception("CropStep: the wait for its stream failed")
            return False
        self._finish_timer.add_time((time.perf_counter() - start) * 1000.0, report=False)
        return True

    def _pose_boxes(self, lost: Mapping[int, float]) -> dict[int, Rect]:
        """The box of each lost player's last pose, where it is the player's own: not from before the player's birth."""
        with self._lock:
            kept: dict[int, tuple[float, Rect]] = {track_id: self._last_poses[track_id] for track_id in lost if track_id in self._last_poses}
        return {track_id: box for track_id, (timestamp, box) in kept.items() if timestamp >= lost[track_id]}

    def _cut(self, crop: Crop, frames: FrameDict, boxes: dict[int, Rect],
             births: Mapping[int, float], current: dict[int, torch.Tensor | None], timestamps: dict[int, float],
             crops_ready: torch.cuda.Event) -> tuple[FrameDict, CropImageDict]:
        """One `crop` of every pose, at its width and height, around its box in `boxes`, else its own, queued on the crop stream,
        carrying its player's birth in `births`; a pose whose image is None (dropped
        before), whose box is NaN (an expired player, `Perception.frames`) or that comes past the model's largest
        batch or `max_players` (counted) goes on with its crop None, stamped with its image's capture time."""
        cropped: FrameDict = {}
        crops: CropImageDict = {}
        width, height = crop.width, crop.height
        zoom: float = 1.0 + crop.settings.padding     # read once, so every pose of this set is cut with the same padding
        for track_id, pose in frames.items():
            cam_id = pose.cam_id
            if cam_id not in current:
                continue
            try:
                image = current[cam_id]
                past: bool = sum(1 for c in crops.values() if c.crop is not None) >= self._limits[crop]
                if past:
                    self._cut_warnings[crop].add()
                if image is None or past or pose[BBox].valid_count < len(BBox.enum()):
                    cropped[track_id] = replace(pose, {}, timestamps.get(cam_id, pose.timestamp))
                    crops[track_id] = Image(crop=None, created_at=births.get(track_id))
                    continue
                image_height, image_width = image.shape[1:3]
                around: Rect = boxes[track_id] if track_id in boxes else pose[BBox].to_rect()
                roi = self._roi(width, height, around.zoom(zoom), image_width, image_height)
                resized = self._crop(width, height, image, roi)
                box = roi.scale(Point2f(1.0 / image_width, 1.0 / image_height))
                cropped[track_id] = replace(pose, {BBox: BBox.from_rect(box)}, timestamps.get(cam_id, pose.timestamp))
                crops[track_id] = Image(crop=resized, ready=crops_ready, box=box, created_at=births.get(track_id))
            except Exception:
                logger.exception(f"Error processing pose {track_id}")
        if timestamps:
            self._cut_warnings[crop].warn(max(timestamps.values()))     # paced by the images' capture time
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


def _reason(crop: Crop, limit: int) -> str:
    """What a crop's drop warning counts: the players past its model's largest batch, else past `max_players`."""
    if crop.model is None:
        return f'players past max_players ({limit})'
    return f'players past the largest batch of {type(crop.model).__name__} ({limit})'
