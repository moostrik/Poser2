# Standard library imports
import logging
import time
from dataclasses import replace
from queue import Empty, Queue
from threading import Lock, Thread, Event

# Local application imports
from modules.camera import CameraTracklets, TrackingStatus
from modules.utils import PerformanceTimer
from ..tracker_base import BaseTracker
from ..tracklet import Tracklet, TrackletDict, TrackletDictCallback, TrackletListCallback
from .panoramic_annotation import PanoramicAnnotation, Rejection
from .observations import ObservationStore
from .rig import Rig
from .rig_sync import RigSync
from .seams import Seams
from .settings import RigSettings, PanoramicTrackerSettings

logger = logging.getLogger(__name__)


class PanoramicTracker(Thread, BaseTracker):
    """Tracks people across a rig of cameras sharing a 360° field of view.

    **The second of two tiers.** Each camera runs YOLO into depthai's `ObjectTracker`
    (`modules/camera/oakd/pipeline.py`): detection, per-frame association, short misses bridged as
    LOST under the same id, and device ids all happen there — but not always de-duplication: NMS
    can pass two boxes on one body, and a dropped person returns under a new id. This class joins
    those per-camera tracks into world identities — same-camera continuations at intake
    (`reacquire_angle`), simultaneous duplicates by the per-tick collapse (`same_cam_angle`), and
    views across seams — it adds no motion model and no per-frame assignment of its own. The parts:

    - `Rig` models the installation and turns a box into a `PanoramicAnnotation` (local angle, world
      azimuth, distance, height); `RigSync` keeps it and the published read-outs in step with
      `RigSettings`.
    - `ObservationStore` holds the per-camera observations — immutable, host-owned ids — grouped
      into world ids (unbounded), and assigns up to `max_players` concurrent worlds to the player
      slots downstream is wired for (`PlayerSlots`).
    - `Seams` applies `SeamSettings`: linking a new view across a seam, splitting and collapsing
      worlds, handing the primary view over between cameras, and blending a world's azimuth.

    This class runs the thread: the intake (filters, same-camera re-acquisition, the dead zone, then
    the seam link), the per-tick expiry and emission, and the callbacks. Two output channels:
    ``add_tracklet_callback`` delivers one primary per player slot — LOST only when no camera
    sees the person; freshness is the consumer's call — and ``add_observation_callback`` every
    observation (its slot on the annotation, None while waiting for one) plus every rejected
    detection, for the panorama.
    """

    def __init__(self, settings: PanoramicTrackerSettings, max_players: int, num_cams: int) -> None:
        super().__init__()

        self._running: bool = False
        self._update_event: Event = Event()
        self._update_time: float = 0.0     # the time of the bang that asked for the tick

        self._input_queue: Queue[CameraTracklets] = Queue()     # each camera's messages as they came, converted on this thread
        # One tick: the intake, the expiry and the emission (its callbacks only store)
        self._timer: PerformanceTimer = PerformanceTimer(name="PanoramicTracker", sample_count=200)

        self.observations: ObservationStore = ObservationStore(max_players)

        self.settings: PanoramicTrackerSettings = settings
        # Each camera owns 360/num_cams degrees of the turn; whatever its field has beyond
        # that is the overlap it shares with its neighbours.
        self.rig: Rig = Rig(settings.fov, 360.0 / num_cams)
        self.rig_sync: RigSync = RigSync(settings, self.rig)
        self.seams: Seams = Seams(self.observations, self.rig, settings)

        # A live rig change only raises this; the tracker thread applies it before its next tick, so
        # the `Rig` is never written while the intake reads it.
        self._rig_changed: Event = Event()
        self._rig_fields = (
            (settings.rig, RigSettings.camera_radius),
            (settings.rig, RigSettings.camera_height),
            (settings.rig, RigSettings.zone_min_radius),
            (settings.rig, RigSettings.zone_max_radius),
            (settings, PanoramicTrackerSettings.foot_offset),
        )
        for owner, field in self._rig_fields:
            owner.bind(field, self._on_rig_changed)

        self._callback_lock = Lock()
        self._tracklet_callbacks: list[TrackletDictCallback] = []       # run in registration order
        self._observation_callbacks: list[TrackletListCallback] = []

        # Detections the intake rejected, latest per device track, with their `Rejection` — published
        # on the observation channel so the panorama can draw them, never on the primary channel.
        # Touched only on the tracker thread (`_add_tracklet` and `_update_and_notify`).
        self._rejected: dict[tuple[int, int], Tracklet] = {}

    def column_to_azimuth(self, cam_id: int, x: float) -> float:
        """World azimuth (degrees, [0, 360)) of a normalised column of camera `cam_id`, through the
        same chain the tracker's own azimuths come from (`Rig.column_to_azimuth`)."""
        return self.rig.column_to_azimuth(cam_id, x)

    # LIFECYCLE
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        super().start()

    def stop(self) -> None:
        self._running = False

        for owner, field in self._rig_fields:
            owner.unbind(field, self._on_rig_changed)

        with self._callback_lock:
            self._tracklet_callbacks.clear()
            self._observation_callbacks.clear()

        if self.is_alive():
            self.join(timeout=1.0)  # Wait for the thread to finish

    def update(self, timestamp: float) -> None:
        """The tracklet bang: a tick at the time of the message that triggered it."""
        if self._running:
            self._update_time = timestamp
            self._update_event.set()

    def run(self) -> None:
        while self._running:
            self._update_event.wait(timeout=0.1)
            self._update_event.clear()

            start: float = time.perf_counter()
            try:
                if self._rig_changed.is_set():
                    self._rig_changed.clear()
                    self._apply_settings()

                while True:
                    try:
                        cam_tracklets: CameraTracklets = self._input_queue.get(block=False)
                    except Empty:
                        break
                    for t in cam_tracklets.tracklets:
                        self._add_tracklet(Tracklet.from_camera(t))

                self._update_and_notify(self._update_time)
            except Exception:
                logger.exception("PanoramicTracker error")
            self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

    def _on_rig_changed(self, _value: object) -> None:
        self._rig_changed.set()

    def _apply_settings(self) -> None:
        """Bring the `Rig` and the published read-outs up to the current rig settings."""
        self.rig_sync.apply()

    # INTAKE
    def _add_tracklet(self, new_tracklet: Tracklet) -> None:
        cam_id: int = new_tracklet.cam_id
        ext_id: int = new_tracklet.external_id
        key: tuple[int, int] = (cam_id, ext_id)

        # The device has finished with this track: its id is now free to be handed to a
        # different person, so the observation leaves the live index. It stays LOST and keeps
        # anchoring until `lost_timeout`, which is what lets a far camera link across a seam
        # after the near one gave up.
        if new_tracklet.is_removed:
            self._rejected.pop(key, None)
            if self.observations.world_of(cam_id, ext_id) is not None:
                self.observations.end_device_track(cam_id, ext_id)
            return

        # No detection this frame, but the device still holds the track: the same id will come
        # back, so the observation stays live.
        if new_tracklet.is_lost:
            self._rejected.pop(key, None)
            if self.observations.world_of(cam_id, ext_id) is not None:
                self.observations.lose(cam_id, ext_id)
            return

        if not new_tracklet.is_active:
            return

        # Annotate first, before any filter: a detection a filter rejects is still drawn on the
        # panorama, labelled with the reason, and it needs its angles for that. Pure geometry, so the
        # order changes nothing that is decided below.
        annotation: PanoramicAnnotation = self.rig.annotate(new_tracklet.roi, cam_id)
        new_tracklet = replace(new_tracklet, annotation=annotation)
        existing: bool = self.observations.world_of(cam_id, ext_id) is not None

        # Too young, too small, or past the zone's far edge: not counted — handled exactly like a
        # missed detection, before every branch below, so nobody is born, re-acquired or linked on
        # it. Someone already tracked goes LOST: their pose carries on from their last box for
        # `pose.frame_source.detection_timeout`, so a jump or a moment of hidden feet changes nothing
        # visible; forgotten after `lost_timeout`; the same person again if they are counted before
        # that. Their latest box is kept with its rejection, so the panorama's mark follows them and says why it
        # is fading.
        reason: Rejection | None = None
        if new_tracklet.external_age_in_frames <= self.settings.age_filter:
            reason = Rejection.YOUNG
        elif new_tracklet.roi.height < self.settings.height_filter:
            reason = Rejection.SMALL
        elif self.settings.zone_filter and self.rig.beyond_zone(annotation.local_angle, annotation.distance):
            reason = Rejection.PAST_EDGE
        if reason is not None:
            if existing:
                self._rejected.pop(key, None)
                self.observations.lose(cam_id, ext_id, latest=self._with_rejection(new_tracklet, reason))
            else:
                self._reject(new_tracklet, reason)
            return

        # Existing observation — refresh in place, even inside the edge dead
        # zone: starving it would freeze its angles and expire it via lost_timeout
        # while the camera still tracks the person.
        if existing:
            self._rejected.pop(key, None)
            self.observations.refresh(new_tracklet)
            return

        # A re-acquisition in the same camera is a continuation, not an arrival, so it is
        # allowed anywhere in frame — including the edge dead zone, which only exists to stop
        # *new* people being born on a seam. A simultaneous duplicate (a second box on one body)
        # is deliberately NOT matched here: the store can be stale after a quiet camera, so it
        # births a world and the same tick's collapse settles it on fresh boxes.
        anchor_world: int | None = self._reacquired_world(new_tracklet)
        if anchor_world is not None:
            self._rejected.pop(key, None)
            self.observations.add(new_tracklet, world_id=anchor_world)
            return

        # Brand-new observations are ignored too close to the FOV edge
        if self.rig.angle_in_edge(annotation.local_angle, self.settings.seam.dead_zone):
            self._reject(new_tracklet, Rejection.DEAD_ZONE)
            return
        # The seam link is attempted for every arrival: the overlap band is geometry for the
        # panorama, not a gate — `linked_world` finds no partner outside `seam.link_angle`, and a
        # fast crossing may only be counted past the band while its anchor is still within reach.
        linked_world: int | None = self.seams.linked_world(new_tracklet)
        if linked_world is not None:
            self._rejected.pop(key, None)
            self.observations.add(new_tracklet, world_id=linked_world)
            return

        # A new person: always tracked. With every player slot in use they wait on the observation
        # channel until one frees (`PlayerSlots`).
        self._rejected.pop(key, None)
        self.observations.add(new_tracklet)

    def _reacquired_world(self, new_tracklet: Tracklet) -> int | None:
        """The world of a LOST observation in the SAME camera that this new one continues.

        The device tracker has no appearance model, so a person it drops returns under a new id.
        Matching on position makes that continuity our rule. Bounded by ``reacquire_angle`` alone —
        a dropped person's box usually changed, so requiring it to agree asks the wrong question.
        Nearest wins. Active views are never matched here: a one-shot comparison against the store
        can be stale (a quiet camera freezes it), so a simultaneous duplicate is settled by the
        per-tick same-camera collapse on fresh boxes instead (`Seams.collapse_worlds`).
        """
        assert isinstance(new_tracklet.annotation, PanoramicAnnotation)
        new_angle: float = new_tracklet.annotation.local_angle
        best_world: int | None = None
        best_diff: float = float('inf')
        for t in self.observations.all():
            if t.cam_id != new_tracklet.cam_id or t.is_active or t.is_removed:
                continue
            if not isinstance(t.annotation, PanoramicAnnotation):
                continue
            diff: float = abs(t.annotation.local_angle - new_angle)
            if diff > self.settings.reacquire_angle:
                continue
            if self._refound_elsewhere(new_tracklet, t.id):
                continue                    # already re-found: this is someone else
            if diff < best_diff:
                best_diff = diff
                best_world = t.id
        return best_world

    def _refound_elsewhere(self, new_tracklet: Tracklet, world_id: int) -> bool:
        """Whether this camera already tracks ``world_id`` actively away from the new track: the
        LOST anchor was re-found elsewhere, so a new track near the anchor is someone else. An
        active view near the new track is not "elsewhere" — it is the duplicate the matcher joins."""
        assert isinstance(new_tracklet.annotation, PanoramicAnnotation)
        new_angle: float = new_tracklet.annotation.local_angle
        for t in self.observations.members(world_id):
            if t.cam_id != new_tracklet.cam_id or not t.is_active:
                continue
            if not isinstance(t.annotation, PanoramicAnnotation):
                continue
            if abs(t.annotation.local_angle - new_angle) > self.settings.same_cam_angle:
                return True
        return False

    @staticmethod
    def _with_rejection(tracklet: Tracklet, reason: Rejection) -> Tracklet:
        assert isinstance(tracklet.annotation, PanoramicAnnotation)
        return replace(tracklet, annotation=replace(tracklet.annotation, rejected=reason))

    def _with_player(self, tracklet: Tracklet) -> Tracklet:
        """The callback copy of an observation, its world's player slot stamped on the annotation.
        The stored observation keeps pure world identity."""
        if not isinstance(tracklet.annotation, PanoramicAnnotation):
            return tracklet
        player: int | None = self.observations.players.slot_of(tracklet.id)
        return replace(tracklet, annotation=replace(tracklet.annotation, player=player))

    def _reject(self, tracklet: Tracklet, reason: Rejection) -> None:
        """Not counted this frame: keep the detection, with its rejection, for the panorama."""
        self._rejected[(tracklet.cam_id, tracklet.external_id)] = self._with_rejection(tracklet, reason)

    # TICK
    def _update_and_notify(self, now: float) -> None:
        # Expire timed-out observations
        for t in self.observations.all():
            if t.is_expired(now, self.settings.lost_timeout):
                self.observations.retire(t.obs_id)

        self.seams.split_worlds()
        self.seams.collapse_worlds()

        # Emit one primary per world holding a player slot, keyed and id-stamped by that slot — the
        # id everything downstream indexes on. A world waiting for a slot is tracked but kept to the
        # observation channel; a world is remembered until `lost_timeout` retires it, LOST only when
        # no camera sees the person. How stale is too stale is the consumer's call: pose stops posing
        # a person after `pose.frame_source.detection_timeout`, and the show reads poses. A world
        # retired just above is still in the store until the end of this tick; it is not emitted.
        # The primary supplies the box and the camera (the crop); the azimuth is the world's blend of
        # its views, so it does not step when the primary changes camera.
        emitted: TrackletDict = {}
        for world_id in self.observations.world_ids():
            primary: Tracklet | None = self.seams.pick_primary(world_id, now)
            if primary is None:
                continue
            player: int | None = self.observations.players.slot_of(world_id)
            if player is None:
                continue
            assert isinstance(primary.annotation, PanoramicAnnotation)
            azimuth: float = self.seams.world_azimuth(world_id, primary)
            emitted[player] = replace(primary, id=player,
                                      annotation=replace(primary.annotation, world_angle=azimuth, player=player))
        self._notify_callback(emitted)

        # Dropped detections a camera has stopped reporting: a device track normally ends with LOST
        # or REMOVED, which clears its entry, but a camera that simply goes quiet does not.
        lost_timeout: float = self.settings.lost_timeout
        for key in [k for k, t in self._rejected.items() if now - t.last_active > lost_timeout]:
            del self._rejected[key]

        # Every live observation, for the calibration view: the two cameras' separate opinions
        # of a person on a seam, which the primaries above deliberately reduce to one — and every
        # detection a filter rejected, so nobody vanishes from the strip without a reason. Each
        # observation's copy carries its world's player slot, None while waiting.
        self._notify_observation_callback(
            [self._with_player(t) for t in self.observations.all() if not t.is_removed]
            + list(self._rejected.values())
        )

        # Drop REMOVED observations and the handover state of worlds that went with them
        for t in self.observations.all():
            if t.status == TrackingStatus.REMOVED:
                self.observations.remove(t.obs_id)
        self.seams.prune(set(self.observations.world_ids()))

        # The panel's live read-outs, at end-of-tick truth: slots freed by the removals just above
        # have moved on to the oldest waiters.
        self.settings.players = self.observations.players.in_use
        self.settings.waiting = self.observations.players.waiting

    # CALLBACKS
    def _notify_callback(self, tracklets: TrackletDict) -> None:
        with self._callback_lock:
            for c in self._tracklet_callbacks:
                c(tracklets)

    def _notify_observation_callback(self, observations: list[Tracklet]) -> None:
        with self._callback_lock:
            for c in self._observation_callbacks:
                c(observations)

    def add_tracklet_callback(self, callback: TrackletDictCallback) -> None:
        with self._callback_lock:
            if callback not in self._tracklet_callbacks:
                self._tracklet_callbacks.append(callback)

    def add_observation_callback(self, callback: TrackletListCallback) -> None:
        """Every live observation each tick, one per camera that can see a person — not one per
        person. For the calibration view; poses come from ``add_tracklet_callback``."""
        with self._callback_lock:
            if callback not in self._observation_callbacks:
                self._observation_callbacks.append(callback)

    def submit_cam_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet message, queued as it came; the tracker's thread converts it."""
        self._input_queue.put(cam_tracklets)
