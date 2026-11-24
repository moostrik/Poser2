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
# one — two active views of one world may drift before they are split, as a factor of the gate.
_SPLIT_FACTOR: float = 1.5

# Least intersection, as a fraction of the smaller box, of two same-camera views that are one player.
_SAME_CAM_OVERLAP: float = 0.25


class Seams:
    """Where two cameras' fields meet, the rules of `SeamSettings`: the world a new observation links
    to (`linked_world`), splitting and collapsing worlds, the view a world is emitted as
    (`pick_primary`) and its azimuth (`world_azimuth`). Owns the handover state, on the tracker
    thread."""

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
        """The world whose other-camera observation, LOST anchors included, matches ``new_tracklet``,
        the closest in azimuth; or None."""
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
        """Detach, the youngest first, each active view that disagrees with its world: more than
        `_SPLIT_FACTOR × seam.link_angle` from every other active view, or more than
        `_SPLIT_FACTOR × same_cam_angle` from an active view of its own camera."""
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
        """Merge worlds whose observations match, within one camera (`_same_camera_pairs`) and across
        cameras (`_collapse_pairs`); the older world wins."""
        for keep_id, drop_id in self._same_camera_pairs() + self._collapse_pairs():
            if self._observations.merge_worlds(keep_id, drop_id):
                self._primary_for_world.pop(drop_id, None)
                self._handed_over_at.pop(drop_id, None)

    # ── handover ───────────────────────────────────────────────────────

    def pick_primary(self, world_id: int, now: float) -> Tracklet | None:
        """The one view a world is emitted as: with no view active the most recently seen; when the
        primary loses the player the best-placed active view at once; otherwise the primary until a
        view beats its edge distance by ``seam.hysteresis``, not within ``seam.hold`` of a forced
        handover. Views inside ``seam.dead_zone`` come last; a tie goes to the lower ``obs_id``."""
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
            chosen = max(weighted(members), key=lambda t: (t.last_active, -t.obs_id))
        elif current is None or not current.is_active:
            heavy: list[Tracklet] = [t for t in active if edge(t) > dead_zone]
            if not heavy and current is not None and edge(current) > dead_zone:
                chosen = current                # held: only edge slivers are active
            else:
                chosen = max(heavy or active, key=lambda t: (edge(t), -t.obs_id))
                if current is not None:
                    self._handed_over_at[world_id] = now
        else:
            best: Tracklet = max(active, key=lambda t: (edge(t), -t.obs_id))
            held: bool = now - self._handed_over_at.get(world_id, -math.inf) < self.settings.seam.hold
            beaten: bool = edge(best) >= edge(current) / self.settings.seam.hysteresis
            chosen = best if best is not current and beaten and not held else current

        self._primary_for_world[world_id] = chosen.obs_id
        return chosen

    def world_azimuth(self, world_id: int, primary: Tracklet) -> float:
        """The azimuth a world is emitted at: the circular mean of its views, LOST ones included, each
        weighted by its distance from its field edge less `seam.dead_zone`; the primary's own when no
        view carries weight."""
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
        """Whether two observations from different cameras are one player: within ``seam.link_angle``
        of world azimuth, and not vetoed by their heights (`_heights_match`)."""
        if a.cam_id == b.cam_id:
            return False
        if not isinstance(a.annotation, PanoramicAnnotation) or not isinstance(b.annotation, PanoramicAnnotation):
            return False
        if self._rig.angle_diff(a.annotation.world_angle, b.annotation.world_angle) > self.settings.seam.link_angle:
            return False
        return self._heights_match(a.annotation.height, b.annotation.height)

    def _heights_match(self, height_a: float, height_b: float) -> bool:
        """Whether two heights agree: `|a - b| / max(a, b)` within ``seam.link_height``, or either
        reading no measurement."""
        if not (height_is_measured(height_a) and height_is_measured(height_b)):
            return True
        largest: float = max(height_a, height_b)
        return abs(height_a - height_b) / largest <= self.settings.seam.link_height

    def _same_camera_pairs(self) -> list[tuple[int, int]]:
        """(keep_id, drop_id) pairs of worlds one camera sees twice: two active views within
        ``same_cam_angle`` of local angle whose boxes overlap by `_SAME_CAM_OVERLAP` of the smaller;
        the lower world id kept, each world in one pair at most."""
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
        """(keep_id, drop_id) pairs of worlds whose observations are mutual nearest matches across
        cameras, one of them active; the older world kept, each world in one pair at most."""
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
            older_a: bool = (oldest_a, a.world_id) < (oldest_b, b.world_id)
            keep_id, drop_id = (a.world_id, b.world_id) if older_a else (b.world_id, a.world_id)
            used.add(a.world_id)
            used.add(b.world_id)
            pairs.append((keep_id, drop_id))
        return pairs
