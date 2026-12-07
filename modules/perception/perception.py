"""Perception, the data pipeline's perception stage: each uploaded image set and the tracker's players, through the crop
step to the models (PERCEPTION.md).

`submit` takes an uploader's image set (`ImageSnapshot`, its snapshot callback) for this stage's own thread
(`utils.Stage`): at most `WAITING` wait, beyond that the oldest is dropped, counted, and goes on in its
place with its images None, as an uploader hands on an upload it dropped. The thread makes a Frame per player
(`frames`): a player whose camera is in the set, with its box at that camera's capture time, until the tracker ends it.
With a `BoxPredictor` the box is the predictor's (predicted to that time when it is enabled), and NaN once its last
detection is past its `max_age`, so the player goes on with NaN points until then; without one it is the tracker's latest. It
hands the frames, the players the tracker has lost and the set to the crop step, which cuts them, a None image's players
with crops None, and hands each size's crops to its models, which hand those players on without results in order. A host person detector, when one is given, is the
last model: it gets each image of a set that is due to it after the crops, and its boxes serve the images after it
(through the OC-SORT tracker and the host tracker). The stage counts its sets, dropped ones included: the crop step and
the detector read their turns from that one count.

The producer's poses come out of here (`add_frames_callback`, the pose pipeline's frame source), and with their set's
capture times by camera (`add_pose_set_callback`), a set its producer did not run on as None."""

import logging
import math
from collections.abc import Mapping
from threading import Lock
from typing import Protocol

from modules.pose import BBox, BBoxAzimuth, Distance, Frame, FrameDict, FrameDictCallback
from modules.camera import TrackerAnnotation, Tracklet
from modules.utils import Broadcast, Rect, Stage

from .box_predictor import BoxPredictor
from .pose import PoseSetCallback
from .upload import GpuImage, ImageSnapshot

logger = logging.getLogger(__name__)

WAITING: int = 2        # image sets waiting for the thread; a newer image makes an older one's poses late



class PoseProducer(Protocol):
    """What makes the poses with points, whose poses come out of this stage: the pose model, of the crop step's poses."""
    def add_pose_set_callback(self, callback: PoseSetCallback) -> None: ...


class CropProducer(Protocol):
    """The crop step that hands the frames to the models (`CropStep`)."""
    def process(self, frames: FrameDict, snapshot: ImageSnapshot, lost: Mapping[int, float], index: int,
                births: Mapping[int, float]) -> None: ...


class Detector(Protocol):
    """A model on the whole images, run last (`person.PersonDetector`)."""
    def is_due(self, index: int) -> bool: ...
    def submit(self, image: GpuImage) -> None: ...


class Perception:
    """The data pipeline's perception stage; see the module docstring."""

    def __init__(self, max_players: int, crops: CropProducer, poses: PoseProducer, detector: Detector | None = None,
                 box_predictor: BoxPredictor | None = None) -> None:
        """`detector` is the host person detector, None where the cameras detect; `box_predictor` the players' boxes'
        age and prediction, None for neither."""
        if max_players <= 0:
            raise ValueError(f"Perception needs at least one player slot, got {max_players}")
        self._max_players: int = max_players
        self._crops: CropProducer = crops
        self._detector: Detector | None = detector
        self._box_predictor: BoxPredictor | None = box_predictor        # on the thread
        self._lock: Lock = Lock()
        self._tracklets: dict[int, Tracklet[TrackerAnnotation | None]] = {}
        self._sizes: dict[int, tuple[int, int]] = {}         # each camera's image width and height, on the thread
        self._index: int = 0        # the sets run, on the thread: the count the models' turns are read from
        self._frames_callbacks: Broadcast[[FrameDict]] = Broadcast(name='Perception poses')
        self._pose_set_callbacks: Broadcast[[FrameDict | None, dict[int, float]]] = Broadcast(name='Perception pose set')
        poses.add_pose_set_callback(self._on_pose_set)
        self._stage: Stage[ImageSnapshot] = Stage('Perception', job=self._run, drop=self._dropped, size=WAITING)

    # ── The pose pipeline's frame source ──────────────────────────────

    @property
    def track_ids(self) -> list[int]:
        """The ids this stage can emit: one slot per player."""
        return list(range(self._max_players))

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        """The producer's poses, a dropped moment's with NaN points, from the producer's thread."""
        self._frames_callbacks.add_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        """Each image set's poses with its capture times by camera, an empty set included and None for one its producer
        did not run on, from the producer's thread, after the frames callbacks."""
        self._pose_set_callbacks.add_callback(callback)

    def _on_pose_set(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        if poses is not None:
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
            logger.warning("Perception: track ids %s are beyond %d slots and produce no pose; the feeding tracker "
                           "has more slots than max_players.", beyond, self._max_players)
        with self._lock:
            self._tracklets = {k: v for k, v in tracklet_dict.items() if k < self._max_players}

    def reset(self) -> None:
        """All players forgotten."""
        with self._lock:
            self._tracklets = {}

    # ── The thread ─────────────────────────────────────────────────────

    def _run(self, snapshot: ImageSnapshot) -> None:
        images, timestamps, ready = snapshot
        index: int = self._index
        for cam_id, image in images.items():
            if image is not None:
                self._sizes[cam_id] = (int(image.shape[2]), int(image.shape[1]))
        with self._lock:
            tracklets: dict[int, Tracklet[TrackerAnnotation | None]] = dict(self._tracklets)
        births: dict[int, float] = {track_id: tracklet.created_at for track_id, tracklet in tracklets.items()}
        lost: dict[int, float] = {track_id: births[track_id] for track_id, tracklet in tracklets.items() if tracklet.is_lost}
        detected: list[GpuImage] = []
        if self._detector is not None and ready is not None and self._detector.is_due(index):
            detected = [GpuImage(cam_id, timestamps[cam_id], image, ready) for cam_id, image in images.items() if image is not None]
        self._crops.process(self.frames(timestamps, self._sizes, tracklets), snapshot, lost, index, births)
        self._index += 1        # counted once: a set whose crop step failed comes again, dropped
        for gpu_image in detected:
            try:
                assert self._detector is not None
                self._detector.submit(gpu_image)
            except Exception:       # caught: the set is handed on already
                logger.exception("Perception: the detector took no image of camera %d", gpu_image.cam_id)

    def _dropped(self, snapshot: ImageSnapshot) -> None:
        """A set dropped here, or one that failed: on in its place with its images None."""
        images, timestamps, _ = snapshot
        self._run(({cam_id: None for cam_id in images}, timestamps, None))

    def frames(self, timestamps: dict[int, float], sizes: dict[int, tuple[int, int]],
               tracklets: dict[int, Tracklet[TrackerAnnotation | None]]) -> FrameDict:
        """A Frame per player whose camera is in the set (`timestamps`, each camera's capture time; `sizes`, each
        camera's image width and height in pixels; `tracklets`, the players), with its box at that time: the box
        predictor's, NaN for a player it has no box for, or without one the tracker's."""
        if self._box_predictor is not None:
            self._box_predictor.keep(set(tracklets))
        frames: FrameDict = {}
        for track_id, tracklet in tracklets.items():
            if tracklet.cam_id not in timestamps or tracklet.cam_id not in sizes:
                continue                    # its camera has no image in this set to crop it from
            timestamp: float = timestamps[tracklet.cam_id]
            try:
                frames[track_id] = self._frame(track_id, tracklet, timestamp)
            except Exception:
                logger.exception("Perception: player %d's frame failed", track_id)
        return frames

    def _frame(self, track_id: int, tracklet: Tracklet[TrackerAnnotation | None], timestamp: float) -> Frame:
        """The player's Frame at `timestamp`; without a box its box and points NaN, so it is cut from nothing and goes
        on with NaN points until the tracker ends it."""
        box: Rect | None = tracklet.roi if self._box_predictor is None else self._box_predictor.box(track_id, tracklet, timestamp)
        features: dict = {}
        if box is not None:
            features[BBox] = BBox.from_rect(box)
        annotation: TrackerAnnotation | None = tracklet.annotation
        if annotation is not None:
            # SingleAngle.from_value wraps degrees-as-radians to [-π, π).
            features[BBoxAzimuth] = BBoxAzimuth.from_value(math.radians(float(annotation.world_angle)))
            # Without a reading the feature stays absent (NaN, score 0.0).
            if not math.isnan(annotation.zone_distance):
                features[Distance] = Distance.from_value(annotation.zone_distance)
        return Frame(track_id=track_id, cam_id=tracklet.cam_id, timestamp=timestamp, features=features)
