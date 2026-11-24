# Standard library imports
import logging
import time
from queue import Empty, Queue
from threading import Thread, Event

# Local application imports
from modules.camera import CameraTracklets, TrackingStatus
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, PerformanceTimer
from .. import (
    Tracklet, TrackletDict, TrackletDictCallback,
)
from .store import TrackletStore

logger = logging.getLogger(__name__)


class OnePerCamTrackerSettings(BaseSettings):
    tracklet_min_age:         Field[int]   = Field(3,    min=0,   max=9,   step=1)
    add_center_threshold:     Field[float] = Field(0.15, min=0.0, max=1.0, step=0.05)
    update_center_threshold:  Field[float] = Field(0.3,  min=0.0, max=1.0, step=0.05)
    timeout:                  Field[float] = Field(2.0,  min=1.0, max=5.0, step=0.1)
    add_height_threshold:     Field[float] = Field(0.5,  min=0.0, max=1.0, step=0.05)
    update_height_threshold:  Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05)
    add_bottom_threshold:     Field[float] = Field(0.2,  min=0.0, max=1.0, step=0.05)


class OnePerCamTracker(Thread):
    def __init__(self, settings: OnePerCamTrackerSettings, num_trackers: int) -> None:
        super().__init__()

        self._running: bool = False
        self._update_event: Event = Event()
        self._update_time: float = 0.0     # the time of the bang that asked for the tick
        self._input_queue: Queue[list[Tracklet]] = Queue()
        # One tick: the intake, the expiry and the emission (its callbacks only store)
        self._timer: PerformanceTimer = PerformanceTimer(name="OnePerCamTracker", sample_count=200)
        self._tracklet_callbacks: Broadcast[[TrackletDict]] = Broadcast(name='OnePerCamTracker tracklets')

        self._num_cams: int = num_trackers
        self.settings: OnePerCamTrackerSettings = settings

        self.store: TrackletStore = TrackletStore(self._num_cams)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        super().start()

    def stop(self) -> None:
        self._running = False
        self._tracklet_callbacks.clear()
        self._update_event.set()
        if self.is_alive():
            self.join(timeout=1.0)

    def update(self, timestamp: float) -> None:
        """The tracklet bang: a tick at the time of the message that triggered it."""
        if self._running:
            self._update_time = timestamp
            self._update_event.set()

    def run(self) -> None:
        while self._running:
            self._update_event.wait()
            self._update_event.clear()
            if not self._running:
                break

            start: float = time.perf_counter()
            try:
                while True:
                    try:
                        tracklets: list[Tracklet] = self._input_queue.get(block=False)
                        self._add_tracklet(tracklets)
                    except Empty:
                        break

                self._update_and_notify(self._update_time)
            except Exception:
                logger.exception("OnePerCamTracker error")
            self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

    def _add_tracklet(self, tracklets: list[Tracklet]) -> None:
        # UPDATE EXISTING TRACKLET
        update_tracklet: Tracklet | None = None
        for t in tracklets:
            if t in self.store:
                update_tracklet = t
                break

        if update_tracklet is not None:
            if update_tracklet.is_removed:
                self.store.retire_tracklet(update_tracklet.cam_id)
                return

            # if tracklet is LOST, too small or too far from center, lose it
            if (
                update_tracklet.is_lost or
                update_tracklet.roi.height < self.settings.update_height_threshold or
                abs(update_tracklet.roi.center.x - 0.5) > self.settings.update_center_threshold
            ):
                self.store.lose_tracklet(update_tracklet.cam_id)
                return

            # else update the tracklet
            self.store.replace_tracklet(update_tracklet.cam_id, update_tracklet)
            return

        # ADD TRACKLET
        add_tracklets: list[Tracklet] = []
        for t in tracklets:

            if t.external_age_in_frames <= self.settings.tracklet_min_age:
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

        add_tracklets = sorted(add_tracklets, key=lambda x: x.external_age_in_frames, reverse=True)
        add_tracklet: Tracklet = add_tracklets[0]
        self.store.add_tracklet(add_tracklet)

    def _update_and_notify(self, now: float) -> None:
        # retire expired tracklets
        for tracklet in self.store.all_tracklets():
            if tracklet.is_expired(now, self.settings.timeout):
                self.store.retire_tracklet(tracklet.id)

        # Notify callbacks
        callback_tracklets: TrackletDict = {}
        for tracklet in self.store.all_tracklets():
            callback_tracklets[tracklet.id] = tracklet
        self._tracklet_callbacks(callback_tracklets)

        # Remove expired tracklets
        for tracklet in self.store.all_tracklets():
            if tracklet.status == TrackingStatus.REMOVED:
                self.store.remove_tracklet(tracklet.id)

    def add_tracklet_callback(self, callback: TrackletDictCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)

    def submit_cam_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        tracklet_list: list[Tracklet] = [Tracklet.from_camera(t) for t in cam_tracklets.tracklets]
        if tracklet_list:
            self._input_queue.put(tracklet_list)
