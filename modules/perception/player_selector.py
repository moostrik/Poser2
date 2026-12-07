# Standard library imports
import logging
import time
from collections.abc import Callable
from dataclasses import replace

# Local application imports
from modules.camera import CameraTracklet, CameraTracklets, TrackingStatus, Tracklet, TrackletDict, TrackletDictCallback
from modules.settings import BaseSettings, Field, Group
from modules.utils import Broadcast, PerformanceTimer, Rect, Stage
from modules.tracker import LOST_TIME
from .player_selection import PlayerGates, expired_slots, first_stamps, select_players, player_slots

logger = logging.getLogger(__name__)

type TrackValues = tuple[int, int, bool, bool, float, float, float, float]      # a track as the selection takes it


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


class PlayerSelectorSettings(BaseSettings):
    """The selector's gates, a hysteresis: strict to become a player, looser to stay one."""
    enter: Group[EnterSettings] = Group(EnterSettings, description="What a track needs to become a player")
    stay:  Group[StaySettings]  = Group(StaySettings, description="What a player needs to stay one")


def player_gates(settings: PlayerSelectorSettings) -> PlayerGates:
    """The selector's gates as the panel has them now."""
    enter, stay = settings.enter, settings.stay
    return PlayerGates(enter.delay, enter.center, enter.height, enter.bottom, stay.center, stay.height)


class PlayerSelector:
    """Up to `max_players` players per camera, as the selection selects them (`select_players`); on its own thread (`utils.Stage`, unbounded: it needs every
    message): each wake takes every waiting message into the intake, and ticks at the newest bang's time when a bang
    came. Each camera message goes on at once, as a camera that selects its players hands it on: its tracklets named with
    their slots and the camera's players (`add_cam_tracklets_callback`)."""

    def __init__(self, settings: PlayerSelectorSettings, num_cams: int, max_players: int) -> None:
        # each camera's messages as they came, and the bangs (their time), converted on this thread
        self._stage: Stage[CameraTracklets | float] = Stage('PlayerSelector', batch=self._run, size=None)
        # One tick: the intake, the expiry and the emission (its callbacks only store)
        self._timer: PerformanceTimer = PerformanceTimer(name="PlayerSelector", sample_count=200)
        self._tracklet_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='PlayerSelector tracklets')
        self._cam_tracklets_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='PlayerSelector camera tracklets')

        self._num_cams: int = num_cams
        self._max_players: int = max_players
        self.settings: PlayerSelectorSettings = settings

        # The players, keyed by track id; touched only on the selector's thread.
        self._tracklets: TrackletDict[None] = {}
        # Each camera's tracks' first stamps, by device id; touched only on the selector's thread.
        self._first_stamps: dict[int, dict[int, float]] = {}
        # The REMOVED players a camera message has handed on, kept until the tick deletes them; the selector's thread's.
        self._removed_sent: set[int] = set()

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._tracklet_callbacks.clear()
        self._cam_tracklets_callbacks.clear()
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
                self._add_tracklet(item)
            else:
                tick = item
        if tick is not None:
            self._update_and_notify(tick)
        self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

    def _add_tracklet(self, message: CameraTracklets) -> None:
        """One message of one camera: its tracks into the camera's slots, the camera's expiry at the message's time, and
        the message on (`_hand_on`)."""
        cam_id: int = message.cam_id
        if cam_id >= self._num_cams:
            logger.warning(f"Tracklets of camera {cam_id}, beyond the {self._num_cams} cameras. Skipping them.")
            return
        now: float = message.timestamp
        if not message.tracklets:       # a frame without tracks
            self._first_stamps.pop(cam_id, None)
        tracklets: list[Tracklet[None]] = [Tracklet.from_camera(t) for t in message.tracklets]
        # a removed player's slot stays its own until the tick that says so
        slots = {track_id: held for track_id, held in self._slots(cam_id).items()
                 if track_id not in self._tracklets or not self._tracklets[track_id].is_removed}
        by_id: dict[int, Tracklet[None]] = {t.device_id: t for t in tracklets}
        tracks: list[TrackValues] = [_track(t) for t in tracklets]
        stamps: dict[int, float] = first_stamps(self._first_stamps.get(cam_id, {}), tracks, now)
        self._first_stamps[cam_id] = stamps
        picked, found = select_players(slots, tracks, stamps, player_gates(self.settings), now)
        for track_id, held in slots.items():
            if track_id in found:
                self._take(track_id, by_id[found[track_id][0]])
            elif held is not None and picked[track_id] is None:
                self._set_status(track_id, TrackingStatus.REMOVED)
            elif held is not None and held[0] in by_id:         # lost by the device, or outside the stay area
                self._set_status(track_id, TrackingStatus.LOST)
        held_now: dict[int, tuple[int, float] | None] = {track_id: (player.device_id, player.last_active)
                                                         for track_id, player in self._tracklets.items()
                                                         if player.cam_id == cam_id and not player.is_removed}
        for track_id in expired_slots(held_now, now, self.settings.stay.timeout):
            self._set_status(track_id, TrackingStatus.REMOVED)
        self._hand_on(message)

    def _hand_on(self, message: CameraTracklets) -> None:
        """The camera message with its tracklets named with their player's slot (None for nobody's) and the camera's
        players by slot, a REMOVED one once, as a camera that selects its players hands it on."""
        players: TrackletDict[None] = {track_id: player for track_id, player in self._tracklets.items()
                                       if player.cam_id == message.cam_id and track_id not in self._removed_sent}
        slots: dict[int, int] = {player.device_id: track_id for track_id, player in players.items() if not player.is_removed}
        tracklets: list[CameraTracklet] = [replace(t, track_id=slots.get(t.id)) for t in message.tracklets]
        self._removed_sent.update(track_id for track_id, player in players.items() if player.is_removed)
        self._cam_tracklets_callbacks(replace(message, tracklets=tracklets, players=players))

    def _slots(self, cam_id: int) -> dict[int, tuple[int, float] | None]:
        """The camera's slots as the selection takes them."""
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
        """The tick: every camera's players to the callbacks, a REMOVED one once, then deleted. Expiry runs per camera
        message (`_add_tracklet`)."""
        self._tracklet_callbacks(dict(self._tracklets))
        for track_id in [k for k, t in self._tracklets.items() if t.is_removed]:
            del self._tracklets[track_id]
            self._removed_sent.discard(track_id)

    def add_tracklet_callback(self, callback: TrackletDictCallback[None]) -> None:
        self._tracklet_callbacks.add_callback(callback)

    def add_cam_tracklets_callback(self, callback: Callable[[CameraTracklets], None]) -> None:
        """Each camera message as handed on, on the selector's thread: its tracklets named with their slots, and the
        camera's players."""
        self._cam_tracklets_callbacks.add_callback(callback)

    def submit_cam_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet message, queued as it came; the selector's thread converts it."""
        self._stage.submit(cam_tracklets)


def _track(tracklet: Tracklet[None]) -> TrackValues:
    """A tracklet as the selection takes it."""
    roi: Rect = tracklet.roi
    return tracklet.device_id, tracklet.device_age, tracklet.is_active, tracklet.is_removed, roi.x, roi.y, roi.width, roi.height
