# Standard library imports
import logging
import time
from dataclasses import replace

# Local application imports
from modules.camera import CameraTracklets, TrackingStatus
from modules.settings import BaseSettings, Field, Group
from modules.utils import Broadcast, PerformanceTimer, Rect, Stage
from .oc_sort_tracker import LOST_TIME
from .player_picker import PlayerGates, expired_slots, first_stamps, pick_players, player_slots
from .tracklet import Tracklet, TrackletDict, TrackletDictCallback

logger = logging.getLogger(__name__)

type TrackValues = tuple[int, int, bool, bool, float, float, float, float]      # a track as the picker takes it


class EnterSettings(BaseSettings):
    """What a track needs to become a player."""
    delay:  Field[float] = Field(0.06, min=0.0, max=0.5, step=0.01,
                                 description="Time from a track's first detection until it can become a player (s)")
    center: Field[float] = Field(0.15, min=0.0, max=1.0, step=0.05,
                                 description="Largest offset of a new player's box center from the frame center (fraction of width)")
    height: Field[float] = Field(0.5,  min=0.0, max=1.0, step=0.05,
                                 description="Minimum box height of a new player (fraction of frame)")
    bottom: Field[float] = Field(0.2,  min=0.0, max=1.0, step=0.05,
                                 description="Largest gap from a new player's box bottom to the frame's bottom (fraction of frame)")


class StaySettings(BaseSettings):
    """What a player needs to stay one, looser than to become one."""
    center:  Field[float] = Field(0.3,  min=0.0, max=1.0, step=0.05,
                                  description="Largest offset of a tracked player's box center from the frame center (fraction of width)")
    height:  Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05,
                                  description="Minimum box height of a tracked player (fraction of frame)")
    timeout: Field[float] = Field(LOST_TIME, min=1.0, max=LOST_TIME, step=0.1,
                                  description="Seconds a player is remembered after their last detection")


class PerCamTrackerSettings(BaseSettings):
    """The picker's gates, a hysteresis: strict to become a player, looser to stay one."""
    enter: Group[EnterSettings] = Group(EnterSettings, description="What a track needs to become a player")
    stay:  Group[StaySettings]  = Group(StaySettings, description="What a player needs to stay one")


def player_gates(settings: PerCamTrackerSettings) -> PlayerGates:
    """The picker's gates as the panel has them now."""
    enter, stay = settings.enter, settings.stay
    return PlayerGates(enter.delay, enter.center, enter.height, enter.bottom, stay.center, stay.height)


class PerCamTracker:
    """Up to `max_players` players per camera, as the picker picks them (`pick_players`), here or with `camera_picks` on
    the camera, whose tracklets then name their slots; on its own thread (`utils.Stage`, unbounded: a tracker needs every
    message): each wake takes every waiting message into the intake, and ticks at the newest bang's time when a bang
    came."""

    def __init__(self, settings: PerCamTrackerSettings, num_cams: int, max_players: int, camera_picks: bool = False) -> None:
        # each camera's messages as they came, and the bangs (their time), converted on this thread
        self._stage: Stage[CameraTracklets | float] = Stage('PerCamTracker', batch=self._run, size=None)
        # One tick: the intake, the expiry and the emission (its callbacks only store)
        self._timer: PerformanceTimer = PerformanceTimer(name="PerCamTracker", sample_count=200)
        self._tracklet_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='PerCamTracker tracklets')

        self._num_cams: int = num_cams
        self._max_players: int = max_players
        self._camera_picks: bool = camera_picks
        self.settings: PerCamTrackerSettings = settings

        # The players, keyed by track id; touched only on the tracker thread.
        self._tracklets: TrackletDict[None] = {}
        # Each camera's tracks' first stamps, by device id; touched only on the tracker thread.
        self._first_stamps: dict[int, dict[int, float]] = {}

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
                if not item.tracklets:      # a frame without tracks
                    self._first_stamps.pop(item.cam_id, None)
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
        if self._camera_picks:
            picked, found = _named_players(slots, tracklets)
        else:
            tracks: list[TrackValues] = [_track(t) for t in tracklets]
            now: float = tracklets[0].timestamp
            stamps: dict[int, float] = first_stamps(self._first_stamps.get(cam_id, {}), tracks, now)
            self._first_stamps[cam_id] = stamps
            picked, found = pick_players(slots, tracks, stamps, player_gates(self.settings), now)
        for track_id, held in slots.items():
            if track_id in found:
                self._take(track_id, by_id[found[track_id][0]])
            elif held is not None and picked[track_id] is None:
                self._set_status(track_id, TrackingStatus.REMOVED)
            elif held is not None and held[0] in by_id:         # lost by the device, or outside the stay area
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
        for track_id in expired_slots(slots, now, self.settings.stay.timeout):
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


def _named_players(slots: dict[int, tuple[int, float] | None], tracklets: list[Tracklet[None]]) \
        -> tuple[dict[int, tuple[int, float] | None], dict[int, TrackValues]]:
    """What `pick_players` returns, of the slots the camera named on its tracklets. A player ends where its track is
    removed or where the camera gave its slot to another track, which takes it with the next message."""
    named: dict[int, Tracklet[None]] = {t.track_id: t for t in tracklets if t.track_id is not None and t.is_active}
    removed: set[int] = {t.device_id for t in tracklets if t.is_removed}
    picked: dict[int, tuple[int, float] | None] = dict(slots)
    found: dict[int, TrackValues] = {}
    for track_id, held in slots.items():
        tracklet: Tracklet[None] | None = named.get(track_id)
        if held is not None and (held[0] in removed or (tracklet is not None and tracklet.device_id != held[0])):
            picked[track_id] = None
        elif tracklet is not None:
            picked[track_id] = tracklet.device_id, tracklet.timestamp
            found[track_id] = _track(tracklet)
    return picked, found


def _track(tracklet: Tracklet[None]) -> TrackValues:
    """A tracklet as the picker takes it."""
    roi: Rect = tracklet.roi
    return tracklet.device_id, tracklet.device_age, tracklet.is_active, tracklet.is_removed, roi.x, roi.y, roi.width, roi.height
