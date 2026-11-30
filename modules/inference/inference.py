"""Inference, the data pipeline's inference stage: each uploaded image set and the tracker's players, through the crop
step to the models (INFERENCE.md).

`submit` takes an uploader's image set (`ImageSnapshot`, its snapshot callback) for this stage's own thread
(`utils.Stage`): at most `WAITING` wait, beyond that the oldest is dropped, counted in `dropped`, and goes on in its
place with its images None, as an uploader hands on an upload it dropped. The thread makes a Frame per player
(`frames`): a player whose camera is in the set, with its box at that camera's capture time, until the tracker ends it. With
`BoxPredictionInferenceSettings` the box is NaN once its last detection is past `detection_timeout`, so the player goes
on with NaN points until then. The box is the tracker's
latest, or, with those settings and `box_prediction` on, predicted to that time by a Kalman filter on
the tracker's boxes, each at its own capture time (`utils.BoxKalmanFilter`, its noise counted in the box's size). It
hands the frames, the players the tracker has lost and the set to the crop step, which cuts them, a None image's players
with crops None, and hands each size's crops to its models, which hand those players on without results in order. A host person detector, when one is given, is the
last model: it gets each image of a set that is due to it after the crops, and its boxes serve the images after it
(through the OC-SORT tracker and the host tracker). The stage counts its sets, dropped ones included: the crop step and
the detector read their turns from that one count.

The producer's poses come out of here (`add_frames_callback`, the pose pipeline's frame source), and with their set's
capture times by camera (`add_pose_set_callback`)."""

import logging
import math
from collections.abc import Mapping
from threading import Lock
from typing import Protocol

import numpy as np

from modules.pose import BBox, BBoxAzimuth, Distance, Frame, FrameDict, FrameDictCallback
from modules.settings import BaseSettings, Field, Widget
from modules.tracker import TrackerAnnotation, Tracklet
from modules.utils import Broadcast, BoxKalmanFilter, Rect, Stage

from .pose import PoseSetCallback
from .preprocessing import GpuImage, ImageSnapshot

logger = logging.getLogger(__name__)

WAITING: int = 2        # image sets waiting for the thread; a newer image makes an older one's poses late
NIS_PUBLISH: float = 1.0    # s between writes of the nis readout, and the time it is the mean over


class FreshnessSettings(BaseSettings):
    """How fresh a player's box must be."""
    # Why freshness is judged here: INFERENCE.md, *The inference stage*.
    detection_timeout: Field[float] = Field(2.0, min=0.1, max=5.0, step=0.05,
                                            description="Seconds after the last detection a player's box is still cropped")


class BoxPredictionSettings(FreshnessSettings):
    """The prediction of each player's box, for a camera whose boxes are older than its images."""
    box_prediction:    Field[bool]  = Field(False, description="Predict each player's box to its image's capture time")
    jitter:            Field[float] = Field(0.005, min=0.0001, max=0.1, widget=Widget.log_slider,
                                            description="Jitter of a still player's box (fraction of the box)")
    level:             Field[float] = Field(2.0, min=0.01, max=100.0, widget=Widget.log_slider,
                                            description="Acceleration the box filter expects (box sizes per second squared)")


class InferenceSettings(BaseSettings):
    """The inference stage's."""
    dropped:           Field[int]   = Field(0, access=Field.READ, description="Image sets dropped: inference fell behind, or failed")


class BoxPredictionInferenceSettings(InferenceSettings, BoxPredictionSettings):
    """The stage's, with the freshness and the box prediction; its fields in the order of the bases: freshness, prediction, monitors."""
    nis:              Field[float] = Field(0.0, access=Field.READ, description="Mean normalized innovation squared of the boxes over the last second; 1.0 on a still player when jitter is set right")


class PoseProducer(Protocol):
    """What makes the crop step's poses into poses with points, whose poses come out of this stage (the pose model, the
    recording's poses in -sim, the camera's)."""
    def add_pose_set_callback(self, callback: PoseSetCallback) -> None: ...


class CropStep(Protocol):
    """The crop step that hands the frames to the models (`CropExtractor`)."""
    def process(self, frames: FrameDict, snapshot: ImageSnapshot, lost: Mapping[int, float], index: int) -> None: ...


class Detector(Protocol):
    """A model on the whole images, run last (`person.PersonDetector`)."""
    def is_due(self, index: int) -> bool: ...
    def submit(self, image: GpuImage) -> None: ...


class Inference:
    """The data pipeline's inference stage; see the module docstring."""

    def __init__(self, settings: InferenceSettings, max_players: int, crops: CropStep, poses: PoseProducer,
                 detector: Detector | None = None) -> None:
        """`detector` is the host person detector, None where the cameras detect."""
        if max_players <= 0:
            raise ValueError(f"Inference needs at least one player slot, got {max_players}")
        self.settings: InferenceSettings = settings
        self._max_players: int = max_players
        self._crops: CropStep = crops
        self._detector: Detector | None = detector
        self._lock: Lock = Lock()
        self._tracklets: dict[int, Tracklet[TrackerAnnotation | None]] = {}
        # per player, on the thread: the filter and the birth of the tracklet it follows
        self._filters: dict[int, tuple[float, BoxKalmanFilter]] = {}
        self._sizes: dict[int, tuple[int, int]] = {}         # each camera's image width and height, on the thread
        self._index: int = 0        # the sets run, on the thread: the count the models' turns are read from
        # The nis readout, on the thread: a running sum over the boxes since the last write
        self._nis_sum: float = 0.0
        self._nis_count: int = 0
        self._nis_published: float | None = None
        self._frames_callbacks: Broadcast[[FrameDict]] = Broadcast(name='Inference poses')
        self._pose_set_callbacks: Broadcast[[FrameDict, dict[int, float]]] = Broadcast(name='Inference pose set')
        poses.add_pose_set_callback(self._on_pose_set)
        self._stage: Stage[ImageSnapshot] = Stage('Inference', job=self._run, drop=self._dropped, size=WAITING,
                                                  on_dropped=self._count_dropped)

    # ── The pose pipeline's frame source ──────────────────────────────

    @property
    def track_ids(self) -> list[int]:
        """The ids this stage can emit: one slot per player."""
        return list(range(self._max_players))

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        """The producer's poses, a dropped moment's with NaN points, from the producer's thread."""
        self._frames_callbacks.add_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        """Each image set's poses with its capture times by camera, an empty set included, from the producer's thread,
        after the frames callbacks."""
        self._pose_set_callbacks.add_callback(callback)

    def _on_pose_set(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        self._frames_callbacks(poses)
        self._pose_set_callbacks(poses, timestamps)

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
        index: int = self._index
        for cam_id, image in images.items():
            if image is not None:
                self._sizes[cam_id] = (int(image.shape[2]), int(image.shape[1]))
        with self._lock:
            tracklets: dict[int, Tracklet[TrackerAnnotation | None]] = dict(self._tracklets)
        lost: dict[int, float] = {track_id: tracklet.created_at for track_id, tracklet in tracklets.items() if tracklet.is_lost}
        detected: list[GpuImage] = []
        if self._detector is not None and ready is not None and self._detector.is_due(index):
            detected = [GpuImage(cam_id, timestamps[cam_id], image, ready) for cam_id, image in images.items() if image is not None]
        self._crops.process(self.frames(timestamps, self._sizes, tracklets), snapshot, lost, index)
        self._index += 1        # counted once: a set whose crop step failed comes again, dropped
        for gpu_image in detected:
            try:
                assert self._detector is not None
                self._detector.submit(gpu_image)
            except Exception:       # caught: the set is handed on already
                logger.exception("Inference: the detector took no image of camera %d", gpu_image.cam_id)

    def _dropped(self, snapshot: ImageSnapshot) -> None:
        """A set dropped here, or one that failed: on in its place with its images None."""
        images, timestamps, _ = snapshot
        self._run(({cam_id: None for cam_id in images}, timestamps, None))

    def frames(self, timestamps: dict[int, float], sizes: dict[int, tuple[int, int]],
               tracklets: dict[int, Tracklet[TrackerAnnotation | None]]) -> FrameDict:
        """A Frame per player whose camera is in the set (`timestamps`, each camera's capture time; `sizes`, each
        camera's image width and height in pixels; `tracklets`, the players), with its box at that time; with
        `BoxPredictionInferenceSettings` a player whose last detection is past `detection_timeout` with its box NaN."""
        for track_id in [k for k in self._filters if k not in tracklets]:
            del self._filters[track_id]

        frames: FrameDict = {}
        # Checked on every image, not when the tracker last published: a latched box goes stale between tracker ticks
        settings: InferenceSettings = self.settings
        detection_timeout: float = settings.detection_timeout if isinstance(settings, BoxPredictionInferenceSettings) else math.inf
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
        """The player's Frame at `timestamp`; `expired`, its last detection past `detection_timeout`
        (`BoxPredictionInferenceSettings`): its box and points NaN, so it is cut from nothing and goes on with NaN points
        until the tracker ends it."""
        features: dict = {}
        if not expired:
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
        settings: InferenceSettings = self.settings
        if not isinstance(settings, BoxPredictionInferenceSettings) or not settings.box_prediction:
            self._filters.pop(track_id, None)
            return roi
        measured = np.array([roi.x, roi.y, roi.x + roi.width, roi.y + roi.height])
        followed: tuple[float, BoxKalmanFilter] | None = self._filters.get(track_id)
        if followed is None or followed[0] != tracklet.created_at:      # a new player on this slot
            followed = (tracklet.created_at, BoxKalmanFilter(measured, tracklet.last_active, settings.jitter, settings.level))
            self._filters[track_id] = followed
        elif tracklet.last_active > followed[1].time:                   # a new detection
            followed[1].jitter = settings.jitter
            followed[1].level = settings.level
            followed[1].update(measured, tracklet.last_active)
            self._record_nis(settings, followed[1].nis, timestamp)
        x0, y0, x1, y1 = (float(v) for v in followed[1].predict(timestamp))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def _record_nis(self, settings: BoxPredictionInferenceSettings, nis: float, timestamp: float) -> None:
        """Add a box's NIS to the running mean and write the mean to the settings when a second has passed."""
        self._nis_sum += nis
        self._nis_count += 1
        if self._nis_published is None:
            self._nis_published = timestamp
        elif timestamp - self._nis_published >= NIS_PUBLISH:
            settings.nis = self._nis_sum / self._nis_count
            self._nis_sum, self._nis_count, self._nis_published = 0.0, 0, timestamp
