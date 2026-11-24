# Standard library imports
import math
from itertools import combinations
from typing import cast

# Local application imports
from ..tracklet import Tracklet
from .panoramic_annotation import PanoramicAnnotation
from .observations import ObservationStore
from .rig import Rig, height_is_measured
from .settings import PanoramicTrackerSettings

# How far past a pair's agreement gate — `seam.link_angle` across cameras, `same_cam_angle` within
# one — two active views of one world may drift before they are split. Above the collapse rule, so
# a pair hovering at the gate is not split and re-collapsed every tick.
_SPLIT_FACTOR: float = 1.5

# Least intersection, as a fraction of the smaller box, for two same-camera views to read as one
# person seen twice: a duplicate box sits on the body it duplicates, while a neighbour's box at a
# similar bearing barely touches it.
_SAME_CAM_OVERLAP: float = 0.25


class Seams:
    """Where two cameras' fields meet: the rules of `SeamSettings`.

    Which world a new observation inside the overlap links to (`linked_world`), which worlds turn out
    to be two people wrongly joined (`split_worlds`) or one person seen twice (`collapse_worlds`),
    which camera's view a world is emitted as, handing over between cameras without flicker
    (`pick_primary`), and at which azimuth (`world_azimuth`). The dead zone is the tracker intake's. Owns the handover state, and runs on the
    tracker thread only.
    """

    def __init__(self, observations: ObservationStore, rig: Rig, settings: PanoramicTrackerSettings) -> None:
        self._observations: ObservationStore = observations
        self._rig: Rig = rig
        self.settings: PanoramicTrackerSettings = settings
        # Last emitted primary per world id, as an observation id — for hysteresis — and when a
        # LOST primary was last replaced, for `seam.hold`.
        self._primary_for_world: dict[int, int] = {}
        self._handed_over_at: dict[int, float] = {}

    # ── linking ────────────────────────────────────────────────────────

    def linked_world(self, new_tracklet: Tracklet) -> int | None:
        """The world whose other-camera observation matches ``new_tracklet`` (closest in azimuth
        wins), or None. LOST observations still anchor, so the link survives the near camera losing
        the person first."""
        assert isinstance(new_tracklet.annotation, PanoramicAnnotation)
        best_world: int | None = None
        best_diff: float = float('inf')
        for t in self._observations.all():
            if t.is_removed:
                continue
            if not self._observations_match(new_tracklet, t):
                continue
            if self._observations.camera_sees_world(new_tracklet.cam_id, t.world_id):
                continue
            assert isinstance(t.annotation, PanoramicAnnotation)
            diff: float = self._rig.angle_diff(new_tracklet.annotation.world_angle, t.annotation.world_angle)
            if diff < best_diff:
                best_diff = diff
                best_world = t.world_id
        return best_world

    def split_worlds(self) -> None:
        """Detach a view that no longer agrees with the rest of its world.

        A seam link can join the wrong pair: two people arrive together and one camera counts the
        second person before the other camera does. Nothing about that link is wrong at the moment it
        is made, so it is repaired when the evidence changes — an active view whose azimuth is more
        than `_SPLIT_FACTOR × seam.link_angle` from every other active view of its world moves to a
        world of its own (the youngest first), and `collapse_worlds` then joins it to its own person.
        Two active views from one camera are two people once their local angles are more than
        `_SPLIT_FACTOR × same_cam_angle` apart; within that they are one person seen twice (a
        double box, or a re-acquired person whose old device track comes back) and stay together —
        the factor leaves room over the collapse gate, so a pair at the gate does not flap.
        Only active views count: a LOST anchor left behind by someone walking on is not a disagreement.
        """
        limit: float = _SPLIT_FACTOR * self.settings.seam.link_angle
        same_cam: float = _SPLIT_FACTOR * self.settings.same_cam_angle

        def annotation(tracklet: Tracklet) -> PanoramicAnnotation:   # of an `active` view, which the filter below checks
            return cast(PanoramicAnnotation, tracklet.annotation)

        for world_id in self._observations.world_ids():
            while True:
                active: list[Tracklet] = [t for t in self._observations.members(world_id)
                                          if t.is_active and isinstance(t.annotation, PanoramicAnnotation)]
                if len(active) < 2:
                    break
                inconsistent: list[Tracklet] = [t for t in active if any(
                    o.cam_id == t.cam_id
                    and abs(annotation(t).local_angle - annotation(o).local_angle) > same_cam
                    for o in active if o is not t) or all(
                    self._rig.angle_diff(annotation(t).world_angle, annotation(o).world_angle) > limit
                    for o in active if o is not t)]
                if not inconsistent:
                    break
                # Observation ids are handed out in order and never reused: the highest is the youngest.
                youngest: Tracklet = max(inconsistent, key=lambda t: t.obs_id)
                if self._observations.detach(youngest.obs_id) is None:
                    break
                if self._primary_for_world.get(world_id) == youngest.obs_id:
                    self._primary_for_world.pop(world_id, None)
                    self._handed_over_at.pop(world_id, None)

    def collapse_worlds(self) -> None:
        """The repair that completes the intake: merge worlds whose observations match each other.
        Across cameras, ambiguous simultaneous arrivals that each got their own world
        (`_collapse_pairs`); within one camera, two views whose fresh boxes converge on one body
        (`_same_camera_pairs`) — the intake never joins a simultaneous track, because its store
        can be stale, so this runs every tick on this tick's boxes and heals a duplicate in the
        tick it is born, before emission. Older world wins."""
        for keep_id, drop_id in self._same_camera_pairs() + self._collapse_pairs():
            if self._observations.merge_worlds(keep_id, drop_id):
                self._primary_for_world.pop(drop_id, None)
                self._handed_over_at.pop(drop_id, None)

    # ── handover ───────────────────────────────────────────────────────

    def pick_primary(self, world_id: int, now: float) -> Tracklet | None:
        """The one view a world is emitted as: sticky, but never a LOST view while another is active.

        - **No member active**: the most recently seen one.
        - **The primary lost the person**: the best-placed active view takes over at once. A LOST
          primary's `last_active` is frozen, so pose would drop a person a camera still sees.
        - **Otherwise** the primary yields only to a view whose distance from its field edge beats
          its own by the ``seam.hysteresis`` ratio.

        The two guards cover different switches. The ratio keeps an active-to-active handover from
        bouncing, since going back needs the ratio again. A forced handover skipped the ratio, so the
        new primary is often the worse-placed view and the ratio would hand the person straight back
        the moment the old camera returns; ``seam.hold`` blocks that for a while after a forced
        handover, so a one-frame miss costs one camera switch, not two.

        Views inside ``seam.dead_zone`` — the ones `world_azimuth` gives no weight — come last in
        both of the first two cases: an exit sliver never takes over from a view firmly in frame
        that merely missed a frame (the device, or a filter no longer counting it), so pose keeps
        the whole body rather than a clipped edge box. Such a view is held LOST until a view that
        carries weight is active again or it is retired; only then does the sliver stand in.
        """
        members: list[Tracklet] = [t for t in self._observations.members(world_id)
                                   if not t.is_removed and isinstance(t.annotation, PanoramicAnnotation)]
        if not members:
            return None

        def edge(t: Tracklet) -> float:
            assert isinstance(t.annotation, PanoramicAnnotation)
            return self._rig.angle_from_edge(t.annotation.local_angle)

        dead_zone: float = self.settings.seam.dead_zone

        def weighted(views: list[Tracklet]) -> list[Tracklet]:
            """The views outside the dead zone, or all of them when none is."""
            return [t for t in views if edge(t) > dead_zone] or views

        current_key: int | None = self._primary_for_world.get(world_id)
        current: Tracklet | None = next((t for t in members if t.obs_id == current_key), None)
        active: list[Tracklet] = [t for t in members if t.is_active]
        chosen: Tracklet
        if not active:
            chosen = max(weighted(members), key=lambda t: t.last_active)
        elif current is None or not current.is_active:
            heavy: list[Tracklet] = [t for t in active if edge(t) > dead_zone]
            if not heavy and current is not None and edge(current) > dead_zone:
                chosen = current                # held: only edge slivers are active
            else:
                chosen = max(heavy or active, key=edge)
                if current is not None:
                    self._handed_over_at[world_id] = now
        else:
            best: Tracklet = max(active, key=edge)
            held: bool = now - self._handed_over_at.get(world_id, -math.inf) < self.settings.seam.hold
            beaten: bool = edge(best) >= edge(current) / self.settings.seam.hysteresis
            chosen = best if best is not current and beaten and not held else current

        self._primary_for_world[world_id] = chosen.obs_id
        return chosen

    def world_azimuth(self, world_id: int, primary: Tracklet) -> float:
        """The azimuth a world is emitted at: its views blended, each weighted by how far it sits
        inside its camera's dead zone.

        Two views at a seam disagree by the parallax residual — up to ~6.6° at the zone's edges, in
        opposite directions — so emitting only the primary's would step by that much whenever the
        primary changes camera. A view's weight is its distance from its field edge less
        `seam.dead_zone`: a new view can only link once it is that far in, so it arrives weighing
        nothing, and one walking out weighs nothing before it is lost. The blend then moves
        continuously through appearance, handover and disappearance, and near the seam it lies
        between the two errors. A circular mean, so views either side of 0° blend across it.

        LOST views blend too, so a view the dead zone discounts never defines the azimuth on its
        own: when the deep view misses a frame — the device, or a filter no longer counting it —
        the edge sliver still holds the primary, but the bearing stays where the person was last
        weighed, and a view the camera still refreshes while it is not counted keeps steering it.
        The primary's own azimuth only when no view carries weight.
        """
        assert isinstance(primary.annotation, PanoramicAnnotation)
        members: list[Tracklet] = [t for t in self._observations.members(world_id)
                                   if not t.is_removed and isinstance(t.annotation, PanoramicAnnotation)]
        dead_zone: float = self.settings.seam.dead_zone
        x: float = 0.0
        y: float = 0.0
        for t in members:
            assert isinstance(t.annotation, PanoramicAnnotation)
            weight: float = max(0.0, self._rig.angle_from_edge(t.annotation.local_angle) - dead_zone)
            angle: float = math.radians(t.annotation.world_angle)
            x += weight * math.cos(angle)
            y += weight * math.sin(angle)
        if math.hypot(x, y) < 1e-9:
            return primary.annotation.world_angle
        return math.degrees(math.atan2(y, x)) % 360.0

    def prune(self, live_worlds: set[int]) -> None:
        """Forget the handover state of worlds that no longer exist."""
        for world_id in list(self._primary_for_world):
            if world_id not in live_worlds:
                del self._primary_for_world[world_id]
                self._handed_over_at.pop(world_id, None)

    # ── rules ──────────────────────────────────────────────────────────

    def _observations_match(self, a: Tracklet, b: Tracklet) -> bool:
        """True if two observations from DIFFERENT cameras are one person.

        **Azimuth** decides: within ``seam.link_angle`` degrees of world bearing. **Height** can veto,
        as a fraction of the larger measured height (``seam.link_height``), scale-free so two cameras
        at different distances agree — but only when both readings are measurements
        (`height_is_measured`), so a jump cannot refuse a link the azimuth supports.
        """
        if a.cam_id == b.cam_id:
            return False
        if not isinstance(a.annotation, PanoramicAnnotation) or not isinstance(b.annotation, PanoramicAnnotation):
            return False
        if self._rig.angle_diff(a.annotation.world_angle, b.annotation.world_angle) > self.settings.seam.link_angle:
            return False
        return self._heights_match(a.annotation.height, b.annotation.height)

    def _heights_match(self, height_a: float, height_b: float) -> bool:
        """The scale-free height veto: `|a - b| / max(a, b)` against ``seam.link_height``, a
        fraction. Passes whenever either side has no usable reading — see `_observations_match`."""
        if not (height_is_measured(height_a) and height_is_measured(height_b)):
            return True
        largest: float = max(height_a, height_b)
        return abs(height_a - height_b) / largest <= self.settings.seam.link_height

    def _same_camera_pairs(self) -> list[tuple[int, int]]:
        """(keep_id, drop_id) pairs of worlds that are one person seen twice by one camera.

        Both views must be active this tick — fresh boxes, so a stale store cannot mislead the
        way it can at intake — within ``same_cam_angle`` of local angle, and overlapping by at
        least `_SAME_CAM_OVERLAP` of the smaller box: a duplicate sits on the body it duplicates,
        a neighbour at a similar bearing barely touches it. The lower world id is the older world
        — ids are handed out in order and never reused — so it wins; each world in at most one
        pair per tick.
        """
        active: list[Tracklet] = [t for t in self._observations.all()
                                  if t.is_active and isinstance(t.annotation, PanoramicAnnotation)]
        used: set[int] = set()
        pairs: list[tuple[int, int]] = []
        for a, b in combinations(active, 2):
            if a.cam_id != b.cam_id or a.world_id == b.world_id:
                continue
            if a.world_id in used or b.world_id in used:
                continue
            assert isinstance(a.annotation, PanoramicAnnotation) and isinstance(b.annotation, PanoramicAnnotation)
            if abs(a.annotation.local_angle - b.annotation.local_angle) > self.settings.same_cam_angle:
                continue
            smaller: float = min(a.roi.area, b.roi.area)
            if smaller <= 0.0 or a.roi.intersect(b.roi).area / smaller < _SAME_CAM_OVERLAP:
                continue
            keep_id, drop_id = (a.world_id, b.world_id) if a.world_id < b.world_id else (b.world_id, a.world_id)
            used.add(a.world_id)
            used.add(b.world_id)
            pairs.append((keep_id, drop_id))
        return pairs

    def _collapse_pairs(self) -> list[tuple[int, int]]:
        """(keep_id, drop_id) pairs of worlds whose observations match across cameras; older world
        wins. Only mutual nearest matches, so an observation already explained by a partner in its
        own world cannot drag a neighbour in; each world in at most one pair."""
        observations: list[Tracklet] = [
            t for t in self._observations.all()
            if not t.is_removed and isinstance(t.annotation, PanoramicAnnotation)
        ]

        def nearest_match(t: Tracklet) -> Tracklet | None:
            best: Tracklet | None = None
            best_diff: float = float('inf')
            assert isinstance(t.annotation, PanoramicAnnotation)
            for o in observations:
                if o is t or not self._observations_match(t, o):
                    continue
                assert isinstance(o.annotation, PanoramicAnnotation)
                diff: float = self._rig.angle_diff(t.annotation.world_angle, o.annotation.world_angle)
                if diff < best_diff:
                    best_diff = diff
                    best = o
            return best

        nearest: list[Tracklet | None] = [nearest_match(t) for t in observations]

        used: set[int] = set()  # world ids already committed to a pair
        pairs: list[tuple[int, int]] = []
        for (i, a), (j, b) in combinations(enumerate(observations), 2):
            if a.world_id == b.world_id:
                continue
            if a.world_id in used or b.world_id in used:
                continue
            # A LOST observation may anchor a merge, but never merge two
            # worlds on lost data alone.
            if not (a.is_active or b.is_active):
                continue
            if nearest[i] is not b or nearest[j] is not a:
                continue
            if any(self._observations.camera_sees_world(t.cam_id, b.world_id)
                   for t in self._observations.members(a.world_id) if t.is_active):
                continue

            # Older world wins
            members_a: list[Tracklet] = self._observations.members(a.world_id)
            members_b: list[Tracklet] = self._observations.members(b.world_id)
            oldest_a: float = min(t.created_at for t in members_a) if members_a else float('inf')
            oldest_b: float = min(t.created_at for t in members_b) if members_b else float('inf')
            keep_id, drop_id = (a.world_id, b.world_id) if oldest_a <= oldest_b else (b.world_id, a.world_id)
            used.add(a.world_id)
            used.add(b.world_id)
            pairs.append((keep_id, drop_id))
        return pairs
