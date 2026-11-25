"""Inference, the data pipeline's inference stage: each uploaded image set and the tracker's players, through the crop
step to the models (INFERENCE.md).

`submit` takes an uploader's image set (`ImageSnapshot`, its snapshot callback) for this stage's own thread
(`utils.Stage`): at most `WAITING` wait, beyond that the oldest is dropped, counted in `dropped`, and goes on as
missing in its place. The thread makes a Frame per player (`frames`): a player whose camera is in the set and whose last
detection is within `detection_timeout` of that camera's capture time, with its box at that capture time. With
`box_prediction`, each player's box is predicted to it by a Kalman filter on the tracker's boxes, each at its own
capture time (`utils.BoxKalmanFilter`, in the image's pixels); without, the tracker's latest box stands. It hands the
frames and the set to the crop step, which cuts them and hands each size's crops to its models; a dropped set's
frames go to the crop step's `missing`, so the models hand them on without results in order. A host person detector,
when one is given, is the last model: it gets each image of the set after the crops (a dropped set's as missing), and
its boxes serve the images after it (through the SORT tracker and the host tracker).

The pose model's poses come out of here (`add_frames_callback`, the pose pipeline's frame source)."""

import logging
import math
from collections.abc import Mapping
from threading import Lock
from typing import Protocol, cast

import numpy as np
import torch

from modules.camera import FrameType
from modules.pose import BBox, BBoxAzimuth, Distance, Frame, FrameDict, FrameDictCallback, Points2D
from modules.settings import BaseSettings, Field
from modules.tracker import TrackerAnnotation, Tracklet
from modules.utils import Broadcast, BoxKalmanFilter, Rect, Stage

from .preprocessing import GpuImage, ImageSnapshot, MissingUpload

logger = logging.getLogger(__name__)

WAITING: int = 2        # image sets waiting for the thread; a newer image makes an older one's poses late


class InferenceSettings(BaseSettings):
    # Why freshness is judged here, and the keypoint window: INFERENCE.md, *The inference stage*.
    detection_timeout: Field[float] = Field(2.0, min=0.1, max=5.0, step=0.05,
                                            description="Seconds after the last detection a player still gets a pose")
    box_prediction:    Field[bool]  = Field(False, description="Predict each player's box to its image's capture time")
    process_noise:     Field[float] = Field(30.0, min=0.0, max=1000.0, step=1.0,
                                            description="How freely the predicted box moves (per second); taken by a new player")
    measurement_noise: Field[float] = Field(1.0, min=0.01, max=100.0, step=0.01,
                                            description="How much the tracker's boxes are doubted; taken by a new player")
    crop_aspect:       Field[float] = Field(0.75, min=0.25, max=4.0, step=0.05,
                                            description="Width over height of the window the camera's keypoints are normalized to (the host crop's 384/512)")
    crop_padding:      Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05,
                                            description="Margin around the box before the window is fitted (fraction; the host crop's padding)")
    dropped:           Field[int]   = Field(0, access=Field.READ, description="Image sets dropped while inference fell behind")


class PoseOutput(Protocol):
    """Where the poses come out of the models (the pose model, or the recording's poses in -sim): found ones, and
    missing ones (a batch that did not run)."""
    def add_frames_callback(self, callback: FrameDictCallback) -> None: ...
    def add_missing_callback(self, callback: FrameDictCallback) -> None: ...


class CropStep(Protocol):
    """The crop step that hands the frames to the models (`CropExtractor`)."""
    def process(self, frames: FrameDict, snapshot: ImageSnapshot) -> None: ...
    def missing(self, frames: FrameDict, timestamps: dict[int, float]) -> None: ...


class Detector(Protocol):
    """A model on the whole images, run last (`person.PersonDetector`)."""
    @property
    def enabled(self) -> bool: ...
    def submit(self, image: GpuImage) -> None: ...
    def missing(self, image: GpuImage) -> None: ...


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
        self._frames_callbacks: Broadcast[[FrameDict]] = Broadcast(name='Inference poses')
        poses.add_frames_callback(self._frames_callbacks)
        self._missing_callbacks: Broadcast[[FrameDict]] = Broadcast(name='Inference missing poses')
        poses.add_missing_callback(self._missing_callbacks)
        self._stage: Stage[ImageSnapshot] = Stage('Inference', job=self._run, missing=self._missing, size=WAITING,
                                                  on_dropped=self._count_dropped)

    # ── The pose pipeline's frame source ──────────────────────────────

    @property
    def track_ids(self) -> list[int]:
        """The ids this stage can emit: one slot per player."""
        return list(range(self._max_players))

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        """The pose model's poses, from the model's thread."""
        self._frames_callbacks.add_callback(callback)

    def add_missing_callback(self, callback: FrameDictCallback) -> None:
        """The poses of a moment dropped here or by the pose model, without points, in its place, from the model's
        thread."""
        self._missing_callbacks.add_callback(callback)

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

    def submit_missing(self, upload: MissingUpload) -> None:
        """An upload dropped before it reached the GPU (an uploader's missing callback): its color images' moment goes
        on as missing in its place; a missing depth is not this stage's."""
        if upload.kind == FrameType.VIDEO:
            self._stage.submit(({}, dict(upload.timestamps), cast(torch.cuda.Event, None)), missing=True)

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
            self._sizes[cam_id] = (int(image.shape[2]), int(image.shape[1]))
        self._crops.process(self.frames(timestamps, self._sizes), snapshot)
        if self._detector is not None and self._detector.enabled:
            for cam_id, image in images.items():
                self._detector.submit(GpuImage(cam_id, timestamps[cam_id], image, ready))

    def _missing(self, snapshot: ImageSnapshot) -> None:
        """A set dropped here or before (its images None, as an uploader hands on a dropped upload): its frames at the
        last known image sizes to the crop step's missing, and its images, where it has them, to the detector's."""
        images, timestamps, ready = snapshot
        self._crops.missing(self.frames(timestamps, self._sizes), timestamps)
        if self._detector is not None and self._detector.enabled:
            for cam_id, image in images.items():
                self._detector.missing(GpuImage(cam_id, timestamps[cam_id], image, ready))

    def frames(self, timestamps: dict[int, float], sizes: dict[int, tuple[int, int]]) -> FrameDict:
        """A Frame per player whose camera is in the set (`timestamps`, each camera's capture time; `sizes`, each
        camera's image width and height in pixels) and whose last detection is within `detection_timeout` of that
        capture time, with its box at that time."""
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
            if tracklet.is_expired(timestamp, detection_timeout):
                continue
            try:
                frames[track_id] = self._frame(track_id, tracklet, timestamp, sizes[tracklet.cam_id])
            except Exception:
                logger.exception("Inference: player %d's frame failed", track_id)
        return frames

    def _frame(self, track_id: int, tracklet: Tracklet[TrackerAnnotation | None], timestamp: float, size: tuple[int, int]) -> Frame:
        features: dict = {}
        if tracklet.keypoints is not None:      # the camera's keypoints belong to its own box
            self._filters.pop(track_id, None)
            window, points = self.keypoint_window(tracklet.roi, tracklet.keypoints)
            features[BBox] = BBox.from_rect(window)
            features[Points2D] = points
        else:
            features[BBox] = BBox.from_rect(self._box(track_id, tracklet, timestamp, size))
        annotation: TrackerAnnotation | None = tracklet.annotation
        if annotation is not None:
            # SingleAngle.from_value wraps degrees-as-radians to [-π, π).
            features[BBoxAzimuth] = BBoxAzimuth.from_value(math.radians(float(annotation.world_angle)))
            # Without a reading the feature stays absent (NaN, score 0.0).
            if not math.isnan(annotation.zone_distance):
                features[Distance] = Distance.from_value(annotation.zone_distance)
        return Frame(track_id=track_id, cam_id=tracklet.cam_id, timestamp=timestamp, features=features)

    def _box(self, track_id: int, tracklet: Tracklet[TrackerAnnotation | None], timestamp: float, size: tuple[int, int]) -> Rect:
        """The player's box at `timestamp`: predicted by its filter with `box_prediction`, else the tracker's."""
        roi: Rect = tracklet.roi
        if not self.settings.box_prediction:
            self._filters.pop(track_id, None)
            return roi
        width, height = size
        measured = np.array([roi.x * width, roi.y * height, (roi.x + roi.width) * width, (roi.y + roi.height) * height])
        followed: tuple[float, BoxKalmanFilter] | None = self._filters.get(track_id)
        if followed is None or followed[0] != tracklet.created_at:      # a new player on this slot
            followed = (tracklet.created_at, BoxKalmanFilter(measured, tracklet.last_active, self.settings.process_noise,
                                                             self.settings.measurement_noise))
            self._filters[track_id] = followed
        elif tracklet.last_active > followed[1].time:                   # a new detection
            followed[1].update(measured, tracklet.last_active)
        x0, y0, x1, y1 = (float(v) for v in followed[1].predict(timestamp))
        return Rect(x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height)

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
