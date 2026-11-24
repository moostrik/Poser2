# Standard library imports
import logging
import time
from dataclasses import replace
from queue import Empty, Queue
from threading import Thread, Event

# Local application imports
from modules.camera import CameraTracklets, TrackingStatus
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, PerformanceTimer
from .tracklet import Tracklet, TrackletDict, TrackletDictCallback

logger = logging.getLogger(__name__)


class OnePerCamTrackerSettings(BaseSettings):
    age_filter:               Field[int]   = Field(3,    min=0,   max=9,   step=1,
                                                   description="Minimum device track age (frames) before a detection counts")
    add_center_threshold:     Field[float] = Field(0.15, min=0.0, max=1.0, step=0.05,
                                                   description="Largest offset of a new player's box center from the frame center (fraction of width)")
    update_center_threshold:  Field[float] = Field(0.3,  min=0.0, max=1.0, step=0.05,
                                                   description="Largest offset of a tracked player's box center from the frame center (fraction of width)")
    lost_timeout:             Field[float] = Field(2.0,  min=1.0, max=5.0, step=0.1,
                                                   description="Seconds a player is remembered after their last detection")
    add_height_threshold:     Field[float] = Field(0.5,  min=0.0, max=1.0, step=0.05,
                                                   description="Minimum box height of a new player (fraction of frame)")
    update_height_threshold:  Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05,
                                                   description="Minimum box height of a tracked player (fraction of frame)")
    add_bottom_threshold:     Field[float] = Field(0.2,  min=0.0, max=1.0, step=0.05,
                                                   description="Largest gap from a new player's box bottom to the frame's bottom (fraction of frame)")


class OnePerCamTracker(Thread):
    def __init__(self, settings: OnePerCamTrackerSettings, num_cams: int) -> None:
        super().__init__()

        self._running: Event = Event()
        self._update_event: Event = Event()
        self._update_time: float = 0.0     # the time of the bang that asked for the tick
        self._input_queue: Queue[CameraTracklets] = Queue()     # each camera's messages as they came, converted on this thread
        # One tick: the intake, the expiry and the emission (its callbacks only store)
        self._timer: PerformanceTimer = PerformanceTimer(name="OnePerCamTracker", sample_count=200)
        self._tracklet_callbacks: Broadcast[[TrackletDict]] = Broadcast(name='OnePerCamTracker tracklets')

        self._num_cams: int = num_cams
        self.settings: OnePerCamTrackerSettings = settings

        # The player per camera, keyed by cam id; touched only on the tracker thread.
        self._tracklets: TrackletDict = {}

    def start(self) -> None:
        if self._running.is_set():
            return
        self._running.set()
        super().start()

    def stop(self) -> None:
        self._running.clear()
        self._tracklet_callbacks.clear()
        self._update_event.set()
        if self.is_alive():
            self.join(timeout=1.0)

    def update(self, timestamp: float) -> None:
        """The tracklet bang: a tick at the time of the message that triggered it."""
        if self._running.is_set():
            self._update_time = timestamp
            self._update_event.set()

    def run(self) -> None:
        while self._running.is_set():
            self._update_event.wait()
            self._update_event.clear()
            if not self._running.is_set():
                break

            start: float = time.perf_counter()
            try:
                while True:
                    try:
                        cam_tracklets: CameraTracklets = self._input_queue.get(block=False)
                    except Empty:
                        break
                    self._add_tracklet([Tracklet.from_camera(t) for t in cam_tracklets.tracklets])

                self._update_and_notify(self._update_time)
            except Exception:
                logger.exception("OnePerCamTracker error")
            self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

    def _add_tracklet(self, tracklets: list[Tracklet]) -> None:
        # UPDATE EXISTING TRACKLET
        update_tracklet: Tracklet | None = None
        for t in tracklets:
            held: Tracklet | None = self._tracklets.get(t.cam_id)
            if held is not None and held.device_id == t.device_id:
                update_tracklet = t
                break

        if update_tracklet is not None:
            if update_tracklet.is_removed:
                self._set_status(update_tracklet.cam_id, TrackingStatus.REMOVED)
                return

            # if tracklet is LOST, too small or too far from center, lose it
            if (
                update_tracklet.is_lost or
                update_tracklet.roi.height < self.settings.update_height_threshold or
                abs(update_tracklet.roi.center.x - 0.5) > self.settings.update_center_threshold
            ):
                self._set_status(update_tracklet.cam_id, TrackingStatus.LOST)
                return

            # else update the tracklet
            self._replace(update_tracklet)
            return

        # ADD TRACKLET
        add_tracklets: list[Tracklet] = []
        for t in tracklets:

            if t.device_age <= self.settings.age_filter:
                continue

            if not t.is_active:
                continue

            if abs(t.roi.center.x - 0.5) > self.settings.add_center_threshold:
                continue

            if t.roi.height < self.settings.add_height_threshold:
                continue

            if t.roi.bottom < 1.0 - self.settings.add_bottom_threshold:
                continue

            add_tracklets.append(t)

        if not add_tracklets:
            return

        add_tracklets = sorted(add_tracklets, key=lambda x: x.device_age, reverse=True)
        add_tracklet: Tracklet = add_tracklets[0]
        self._add(add_tracklet)

    def _add(self, tracklet: Tracklet) -> None:
        """The camera's new player, on its cam id, while the camera has none."""
        cam_id: int = tracklet.cam_id
        if cam_id in self._tracklets:
            logger.warning(f"Tracklet with cam_id {cam_id} already exists. Skipping addition.")
            return
        if cam_id >= self._num_cams:
            logger.warning(f"Tracklet with cam_id {cam_id} exceeds max size {self._num_cams}. Skipping addition.")
            return
        self._tracklets[cam_id] = replace(tracklet, track_id=cam_id, status=TrackingStatus.NEW)

    def _replace(self, tracklet: Tracklet) -> None:
        """The camera's player detected again: the new box, its creation kept; never NEW."""
        old: Tracklet = self._tracklets[tracklet.cam_id]
        status: TrackingStatus = tracklet.status
        if status == TrackingStatus.NEW:
            status = TrackingStatus.TRACKED
        last_active: float = tracklet.last_active
        if tracklet.status == TrackingStatus.LOST:
            last_active = max(old.last_active, tracklet.last_active)
        self._tracklets[tracklet.cam_id] = replace(tracklet, track_id=tracklet.cam_id, created_at=old.created_at,
                                                   last_active=last_active, status=status)

    def _set_status(self, cam_id: int, status: TrackingStatus) -> None:
        self._tracklets[cam_id] = replace(self._tracklets[cam_id], status=status)

    def _update_and_notify(self, now: float) -> None:
        # retire expired tracklets
        for cam_id, tracklet in list(self._tracklets.items()):
            if tracklet.is_expired(now, self.settings.lost_timeout):
                self._set_status(cam_id, TrackingStatus.REMOVED)

        # Notify callbacks
        self._tracklet_callbacks(dict(self._tracklets))

        # Remove expired tracklets
        for cam_id in [c for c, t in self._tracklets.items() if t.status == TrackingStatus.REMOVED]:
            del self._tracklets[cam_id]

    def add_tracklet_callback(self, callback: TrackletDictCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)

    def submit_cam_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet message, queued as it came; the tracker's thread converts it."""
        self._input_queue.put(cam_tracklets)
