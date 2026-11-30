# Standard library imports
import logging
import time
from dataclasses import replace

# Local application imports
from modules.camera import CameraTracklets, TrackingStatus
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, PerformanceTimer, Rect, Stage
from .player_picker import PlayerGates, expired_slots, pick_players, player_slots
from .tracklet import Tracklet, TrackletDict, TrackletDictCallback

logger = logging.getLogger(__name__)


class PerCamTrackerSettings(BaseSettings):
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


def player_gates(settings: PerCamTrackerSettings) -> PlayerGates:
    """The picker's thresholds as the panel has them now."""
    return PlayerGates(settings.age_filter, settings.add_center_threshold, settings.update_center_threshold,
                       settings.add_height_threshold, settings.update_height_threshold, settings.add_bottom_threshold)


class PerCamTracker:
    """Up to `max_players` players per camera, as the picker picks them (`pick_players`), on its own thread
    (`utils.Stage`, unbounded: a tracker needs every message): each wake takes every waiting message into the intake, and
    ticks at the newest bang's time when a bang came."""

    def __init__(self, settings: PerCamTrackerSettings, num_cams: int, max_players: int) -> None:
        # each camera's messages as they came, and the bangs (their time), converted on this thread
        self._stage: Stage[CameraTracklets | float] = Stage('PerCamTracker', batch=self._run, size=None)
        # One tick: the intake, the expiry and the emission (its callbacks only store)
        self._timer: PerformanceTimer = PerformanceTimer(name="PerCamTracker", sample_count=200)
        self._tracklet_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='PerCamTracker tracklets')

        self._num_cams: int = num_cams
        self._max_players: int = max_players
        self.settings: PerCamTrackerSettings = settings

        # The players, keyed by track id; touched only on the tracker thread.
        self._tracklets: TrackletDict[None] = {}

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._tracklet_callbacks.clear()
        self._stage.stop()

    def update(self, timestamp: float) -> None:
        """The tracklet bang: a tick at the time of the message that triggered it."""
        self._stage.submit(timestamp)

    def _run(self, items: list[CameraTracklets | float]) -> None:
        """The waiting messages into the intake, in the order they came; then a tick at the newest bang's time."""
        start: float = time.perf_counter()
        tick: float | None = None
        for item in items:
            if isinstance(item, CameraTracklets):
                self._add_tracklet([Tracklet.from_camera(t) for t in item.tracklets])
            else:
                tick = item
        if tick is not None:
            self._update_and_notify(tick)
        self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

    def _add_tracklet(self, tracklets: list[Tracklet[None]]) -> None:
        """One message of one camera, into its slots."""
        if not tracklets:
            return
        cam_id: int = tracklets[0].cam_id
        if cam_id >= self._num_cams:
            logger.warning(f"Tracklets of camera {cam_id}, beyond the {self._num_cams} cameras. Skipping them.")
            return
        # a removed player's slot stays its own until the tick that says so
        slots = {track_id: held for track_id, held in self._slots(cam_id).items()
                 if track_id not in self._tracklets or not self._tracklets[track_id].is_removed}
        by_id: dict[int, Tracklet[None]] = {t.device_id: t for t in tracklets}
        picked, found = pick_players(slots, [_track(t) for t in tracklets], player_gates(self.settings), tracklets[0].timestamp)
        for track_id, held in slots.items():
            if track_id in found:
                self._take(track_id, by_id[found[track_id][0]])
            elif held is not None and picked[track_id] is None:
                self._set_status(track_id, TrackingStatus.REMOVED)
            elif held is not None and held[0] in by_id:         # lost by the device, or outside the hold area
                self._set_status(track_id, TrackingStatus.LOST)

    def _slots(self, cam_id: int) -> dict[int, tuple[int, float] | None]:
        """The camera's slots as the picker takes them."""
        slots: dict[int, tuple[int, float] | None] = {}
        for track_id, free in player_slots(cam_id, self._max_players).items():
            slots[track_id] = free
            if track_id in self._tracklets:
                held: Tracklet[None] = self._tracklets[track_id]
                slots[track_id] = held.device_id, held.last_active
        return slots

    def _take(self, track_id: int, tracklet: Tracklet[None]) -> None:
        """A slot's player as found now: NEW on a free slot; else the new box, its creation kept, never NEW."""
        old: Tracklet[None] | None = self._tracklets.get(track_id)
        if old is None:
            self._tracklets[track_id] = replace(tracklet, track_id=track_id, status=TrackingStatus.NEW)
        else:
            self._tracklets[track_id] = replace(tracklet, track_id=track_id, created_at=old.created_at,
                                                status=TrackingStatus.TRACKED)

    def _set_status(self, track_id: int, status: TrackingStatus) -> None:
        self._tracklets[track_id] = replace(self._tracklets[track_id], status=status)

    def _update_and_notify(self, now: float) -> None:
        # retire expired tracklets
        slots = {track_id: (t.device_id, t.last_active) for track_id, t in self._tracklets.items()}
        for track_id in expired_slots(slots, now, self.settings.lost_timeout):
            self._set_status(track_id, TrackingStatus.REMOVED)

        # Notify callbacks
        self._tracklet_callbacks(dict(self._tracklets))

        # Remove expired tracklets
        for track_id in [k for k, t in self._tracklets.items() if t.is_removed]:
            del self._tracklets[track_id]

    def add_tracklet_callback(self, callback: TrackletDictCallback[None]) -> None:
        self._tracklet_callbacks.add_callback(callback)

    def submit_cam_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet message, queued as it came; the tracker's thread converts it."""
        self._stage.submit(cam_tracklets)


def _track(tracklet: Tracklet[None]) -> tuple[int, int, bool, bool, float, float, float, float]:
    """A tracklet as the picker takes it."""
    roi: Rect = tracklet.roi
    return tracklet.device_id, tracklet.device_age, tracklet.is_active, tracklet.is_removed, roi.x, roi.y, roi.width, roi.height
