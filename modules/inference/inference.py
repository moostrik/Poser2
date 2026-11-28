"""Inference, the data pipeline's inference stage: each uploaded image set and the tracker's players, through the crop
step to the models (INFERENCE.md).

`submit` takes an uploader's image set (`ImageSnapshot`, its snapshot callback) for this stage's own thread
(`utils.Stage`): at most `WAITING` wait, beyond that the oldest is dropped, counted in `dropped`, and goes on in its
place with its images None, as an uploader hands on an upload it dropped. The thread makes a Frame per player
(`frames`): a player whose camera is in the set, with its box at that camera's capture time, or NaN once its last
detection is past `detection_timeout`, so it goes on with NaN points until the tracker ends it. With `box_prediction`, each player's box is predicted to it
by a Kalman filter on the tracker's boxes, each at its own capture time (`utils.BoxKalmanFilter`, its noise counted
in the box's size); without, the tracker's latest box stands. It hands the frames
and the set to the crop step, which cuts them, a None image's players with crops None, and hands each size's crops to
its models, which hand those players on without results in order. A host person detector, when one is given, is the
last model: it gets each image of the set after the crops, and its boxes serve the images after it (through the SORT
tracker and the host tracker).

The pose model's poses come out of here (`add_frames_callback`, the pose pipeline's frame source)."""

import logging
import math
from collections.abc import Mapping
from threading import Lock
from typing import Protocol

import numpy as np

from modules.pose import BBox, BBoxAzimuth, Distance, Frame, FrameDict, FrameDictCallback, Points2D
from modules.settings import BaseSettings, Field, Widget
from modules.tracker import TrackerAnnotation, Tracklet
from modules.utils import Broadcast, BoxKalmanFilter, Rect, Stage

from .preprocessing import GpuImage, ImageSnapshot

logger = logging.getLogger(__name__)

WAITING: int = 2        # image sets waiting for the thread; a newer image makes an older one's poses late
NIS_PUBLISH: float = 1.0    # s between writes of the nis readout, and the time it is the mean over


class InferenceSettings(BaseSettings):
    # Why freshness is judged here, and the keypoint window: INFERENCE.md, *The inference stage*.
    detection_timeout: Field[float] = Field(2.0, min=0.1, max=5.0, step=0.05,
                                            description="Seconds after the last detection a player's box is still cropped")
    box_prediction:    Field[bool]  = Field(False, description="Predict each player's box to its image's capture time")
    jitter:            Field[float] = Field(0.005, min=0.0001, max=0.1, widget=Widget.log_slider,
                                            description="Jitter of a still player's box (fraction of the box)")
    level:             Field[float] = Field(2.0, min=0.01, max=100.0, widget=Widget.log_slider,
                                            description="Acceleration the box filter expects (box sizes per second squared)")
    crop_aspect:       Field[float] = Field(0.75, min=0.25, max=4.0, step=0.05,
                                            description="Width over height of the window the camera's keypoints are normalized to (the host crop's 384/512)")
    crop_padding:      Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05,
                                            description="Margin around the box before the window is fitted (fraction; the host crop's padding)")
    dropped:           Field[int]   = Field(0, access=Field.READ, description="Image sets dropped while inference fell behind")
    nis:               Field[float] = Field(0.0, access=Field.READ, description="Mean normalized innovation squared of the boxes over the last second; 1.0 on a still player when jitter is set right")


class PoseOutput(Protocol):
    """Where the poses come out of the models (the pose model, or the recording's poses in -sim)."""
    def add_frames_callback(self, callback: FrameDictCallback) -> None: ...


class CropStep(Protocol):
    """The crop step that hands the frames to the models (`CropExtractor`)."""
    def process(self, frames: FrameDict, snapshot: ImageSnapshot) -> None: ...


class Detector(Protocol):
    """A model on the whole images, run last (`person.PersonDetector`)."""
    def submit(self, image: GpuImage) -> None: ...


class Inference:
    """The data pipeline's inference stage; see the module docstring."""

    def __init__(self, settings: InferenceSettings, max_players: int, crops: CropStep, poses: PoseOutput,
                 detector: Detector | None = None, frame_aspect: float = 1.0) -> None:
        """`detector` is the host person detector, None where the cameras detect; `frame_aspect` is the delivered
        frame's width over its height, the one thing the keypoint window needs to know about the image; it is 1.0 for
        the square frames of the rigs."""
        if max_players <= 0:
            raise ValueError(f"Inference needs at least one player slot, got {max_players}")
        self.settings: InferenceSettings = settings
        self.frame_aspect: float = frame_aspect
        self._max_players: int = max_players
        self._crops: CropStep = crops
        self._detector: Detector | None = detector
        self._lock: Lock = Lock()
        self._tracklets: dict[int, Tracklet[TrackerAnnotation | None]] = {}
        # per player, on the thread: the filter and the birth of the tracklet it follows
        self._filters: dict[int, tuple[float, BoxKalmanFilter]] = {}
        self._sizes: dict[int, tuple[int, int]] = {}         # each camera's image width and height, on the thread
        # The nis readout, on the thread: a running sum over the boxes since the last write
        self._nis_sum: float = 0.0
        self._nis_count: int = 0
        self._nis_published: float | None = None
        self._frames_callbacks: Broadcast[[FrameDict]] = Broadcast(name='Inference poses')
        poses.add_frames_callback(self._frames_callbacks)
        self._stage: Stage[ImageSnapshot] = Stage('Inference', job=self._run, drop=self._dropped, size=WAITING,
                                                  on_dropped=self._count_dropped)

    # ── The pose pipeline's frame source ──────────────────────────────

    @property
    def track_ids(self) -> list[int]:
        """The ids this stage can emit: one slot per player."""
        return list(range(self._max_players))

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        """The pose model's poses, a dropped moment's with NaN points, from the model's thread."""
        self._frames_callbacks.add_callback(callback)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        """The stage's thread; its models are started first, as it hands them items from the start."""
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    # ── Input ──────────────────────────────────────────────────────────

    def submit(self, snapshot: ImageSnapshot) -> None:
        """An uploaded image set (an uploader's snapshot callback), queued for the thread."""
        self._stage.submit(snapshot)

    def set_tracklets(self, tracklet_dict: Mapping[int, Tracklet[TrackerAnnotation | None]]) -> None:
        """The tracker's players, by track_id (its tracklet callback)."""
        beyond: list[int] = [k for k in tracklet_dict if k >= self._max_players]
        if beyond:
            logger.warning("Inference: track ids %s are beyond %d slots and produce no pose; the feeding tracker "
                           "has more slots than max_players.", beyond, self._max_players)
        with self._lock:
            self._tracklets = {k: v for k, v in tracklet_dict.items() if k < self._max_players}

    def reset(self) -> None:
        """All players forgotten."""
        with self._lock:
            self._tracklets = {}

    # ── The thread ─────────────────────────────────────────────────────

    def _count_dropped(self, total: int) -> None:
        self.settings.dropped = total

    def _run(self, snapshot: ImageSnapshot) -> None:
        images, timestamps, ready = snapshot
        for cam_id, image in images.items():
            if image is not None:
                self._sizes[cam_id] = (int(image.shape[2]), int(image.shape[1]))
        self._crops.process(self.frames(timestamps, self._sizes), snapshot)
        if self._detector is not None and ready is not None:
            for cam_id, image in images.items():
                if image is not None:
                    self._detector.submit(GpuImage(cam_id, timestamps[cam_id], image, ready))

    def _dropped(self, snapshot: ImageSnapshot) -> None:
        """A set dropped here: on in its place with its images None."""
        images, timestamps, _ = snapshot
        self._run(({cam_id: None for cam_id in images}, timestamps, None))

    def frames(self, timestamps: dict[int, float], sizes: dict[int, tuple[int, int]]) -> FrameDict:
        """A Frame per player whose camera is in the set (`timestamps`, each camera's capture time; `sizes`, each
        camera's image width and height in pixels), with its box at that time; a player whose last detection is past
        `detection_timeout` with its box NaN."""
        with self._lock:
            tracklets: dict[int, Tracklet[TrackerAnnotation | None]] = dict(self._tracklets)
        for track_id in [k for k in self._filters if k not in tracklets]:
            del self._filters[track_id]

        frames: FrameDict = {}
        # Checked on every image, not when the tracker last published: a latched box goes stale between tracker ticks
        detection_timeout: float = self.settings.detection_timeout
        for track_id, tracklet in tracklets.items():
            if tracklet.cam_id not in timestamps or tracklet.cam_id not in sizes:
                continue                    # its camera has no image in this set to crop it from
            timestamp: float = timestamps[tracklet.cam_id]
            try:
                frames[track_id] = self._frame(track_id, tracklet, timestamp, tracklet.is_expired(timestamp, detection_timeout))
            except Exception:
                logger.exception("Inference: player %d's frame failed", track_id)
        return frames

    def _frame(self, track_id: int, tracklet: Tracklet[TrackerAnnotation | None], timestamp: float, expired: bool) -> Frame:
        """The player's Frame at `timestamp`; `expired`, its last detection past `detection_timeout`: its box and points
        NaN, so it is cut from nothing and goes on with NaN points until the tracker ends it."""
        features: dict = {}
        if expired:
            pass
        elif tracklet.keypoints is not None:      # the camera's keypoints belong to its own box
            self._filters.pop(track_id, None)
            window, points = self.keypoint_window(tracklet.roi, tracklet.keypoints)
            features[BBox] = BBox.from_rect(window)
            features[Points2D] = points
        else:
            features[BBox] = BBox.from_rect(self._box(track_id, tracklet, timestamp))
        annotation: TrackerAnnotation | None = tracklet.annotation
        if annotation is not None:
            # SingleAngle.from_value wraps degrees-as-radians to [-π, π).
            features[BBoxAzimuth] = BBoxAzimuth.from_value(math.radians(float(annotation.world_angle)))
            # Without a reading the feature stays absent (NaN, score 0.0).
            if not math.isnan(annotation.zone_distance):
                features[Distance] = Distance.from_value(annotation.zone_distance)
        return Frame(track_id=track_id, cam_id=tracklet.cam_id, timestamp=timestamp, features=features)

    def _box(self, track_id: int, tracklet: Tracklet[TrackerAnnotation | None], timestamp: float) -> Rect:
        """The player's box at `timestamp`: predicted by its filter with `box_prediction`, else the tracker's."""
        roi: Rect = tracklet.roi
        if not self.settings.box_prediction:
            self._filters.pop(track_id, None)
            return roi
        measured = np.array([roi.x, roi.y, roi.x + roi.width, roi.y + roi.height])
        followed: tuple[float, BoxKalmanFilter] | None = self._filters.get(track_id)
        if followed is None or followed[0] != tracklet.created_at:      # a new player on this slot
            followed = (tracklet.created_at, BoxKalmanFilter(measured, tracklet.last_active, self.settings.jitter,
                                                             self.settings.level))
            self._filters[track_id] = followed
        elif tracklet.last_active > followed[1].time:                   # a new detection
            followed[1].jitter = self.settings.jitter
            followed[1].level = self.settings.level
            followed[1].update(measured, tracklet.last_active)
            self._record_nis(followed[1].nis, timestamp)
        x0, y0, x1, y1 = (float(v) for v in followed[1].predict(timestamp))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def _record_nis(self, nis: float, timestamp: float) -> None:
        """Add a box's NIS to the running mean and write the mean to the settings when a second has passed."""
        self._nis_sum += nis
        self._nis_count += 1
        if self._nis_published is None:
            self._nis_published = timestamp
        elif timestamp - self._nis_published >= NIS_PUBLISH:
            self.settings.nis = self._nis_sum / self._nis_count
            self._nis_sum, self._nis_count, self._nis_published = 0.0, 0, timestamp

    def keypoint_window(self, roi: Rect, keypoints: np.ndarray) -> tuple[Rect, Points2D]:
        """The window the host crop would cut for this box, normalized to the frame, and the camera's
        keypoints normalized to it: the box padded, then grown to `crop_aspect` about its center, the
        aspect judged in the frame's own proportions (`frame_aspect`)."""
        aspect: float = self.settings.crop_aspect
        padding: float = self.settings.crop_padding
        w: float = self.frame_aspect
        box = Rect(roi.x * w, roi.y, roi.width * w, roi.height).zoom(1.0 + padding)
        window = Rect(0.0, 0.0, aspect, 1.0).aspect_fill(box)
        x = (keypoints[:, 0] * w - window.x) / window.width
        y = (keypoints[:, 1] - window.y) / window.height
        points = Points2D.from_xy_arrays(x, y, keypoints[:, 2].astype(np.float32))
        return Rect(window.x / w, window.y, window.width / w, window.height), points
