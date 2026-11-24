# Standard library imports
import logging
from dataclasses import replace

# Local application imports
from modules.camera import TrackingStatus

from ..tracklet import Tracklet
from .panoramic_annotation import PanoramicAnnotation
from .players import PlayerSlots

logger = logging.getLogger(__name__)


ObsId = int
DeviceKey = tuple[int, int]  # (cam_id, device_id) — only meaningful while a device track lives


class ObservationStore:
    """The per-camera observations, keyed by an ``obs_id`` handed out once, grouped into worlds
    (``world_id``, handed out once), with a live index by ``(cam_id, device_id)`` while a device
    track lives, and the player slots of the worlds (`players`)."""

    def __init__(self, max_players: int) -> None:
        self._obs: dict[ObsId, Tracklet[PanoramicAnnotation]] = {}
        self._live: dict[DeviceKey, ObsId] = {}
        self._world_members: dict[int, set[ObsId]] = {}
        self._world_for: dict[ObsId, int] = {}
        self._next_obs_id: ObsId = 0
        self._next_world_id: int = 0
        self.players: PlayerSlots = PlayerSlots(max_players)

    # ── live-index lookups ─────────────────────────────────────────────

    def world_of(self, cam_id: int, device_id: int) -> int | None:
        """The world of the live device track with this id, or None; an ended device track is not
        live."""
        obs_id: ObsId | None = self._live.get((cam_id, device_id))
        return None if obs_id is None else self._world_for.get(obs_id)

    def live(self, cam_id: int, device_id: int) -> Tracklet[PanoramicAnnotation] | None:
        """The observation of the LIVE device track with this id, or None."""
        obs_id: ObsId | None = self._live.get((cam_id, device_id))
        return None if obs_id is None else self._obs.get(obs_id)

    # ── mutation ───────────────────────────────────────────────────────

    def add(self, tracklet: Tracklet[PanoramicAnnotation], world_id: int | None = None) -> int | None:
        """
        Store a brand-new observation. If `world_id` is None, a fresh world is created (and given a
        player slot if one is free); otherwise the observation is linked into the existing world.
        Returns the world id, or None for an unknown `world_id`.
        """
        key: DeviceKey = (tracklet.cam_id, tracklet.device_id)
        if key in self._live:
            logger.warning(f"add on live key {key}; use refresh.")
            return self._world_for.get(self._live[key])

        if world_id is None:
            world_id = self._next_world_id
            self._next_world_id += 1
            self.players.add(world_id)
        elif world_id not in self._world_members:
            logger.warning(f"add linking to unknown world {world_id}.")
            return None

        obs_id: ObsId = self._next_obs_id
        self._next_obs_id += 1

        self._obs[obs_id] = replace(tracklet, world_id=world_id, obs_id=obs_id, status=TrackingStatus.NEW)
        self._live[key] = obs_id
        self._world_members.setdefault(world_id, set()).add(obs_id)
        self._world_for[obs_id] = world_id
        return world_id

    def refresh(self, new_tracklet: Tracklet[PanoramicAnnotation]) -> int:
        """
        Refresh the live observation for this device track with a new detection. Preserves
        `created_at` and the observation's identity. A missed detection is `lose`.
        """
        key: DeviceKey = (new_tracklet.cam_id, new_tracklet.device_id)
        obs_id: ObsId | None = self._live.get(key)
        old_tracklet: Tracklet[PanoramicAnnotation] | None = None if obs_id is None else self._obs.get(obs_id)
        if obs_id is None or old_tracklet is None:
            logger.warning(f"Attempted to refresh non-live observation {key}.")
            return -1

        status: TrackingStatus = new_tracklet.status
        if status == TrackingStatus.NEW:
            status = TrackingStatus.TRACKED  # a replaced tracklet can not be NEW

        world_id: int = self._world_for[obs_id]
        self._obs[obs_id] = replace(
            new_tracklet,
            world_id=world_id,
            obs_id=obs_id,
            created_at=old_tracklet.created_at,
            status=status,
        )
        return world_id

    def lose(self, cam_id: int, device_id: int, latest: Tracklet[PanoramicAnnotation] | None = None) -> None:
        """Mark the live observation LOST, still live. With `latest`, a detection the intake does not
        count, its newest `roi` and `annotation` are kept but `last_active` is not advanced."""
        obs_id: ObsId | None = self._live.get((cam_id, device_id))
        if obs_id is None or obs_id not in self._obs:
            logger.warning(f"Attempted to lose non-live observation {(cam_id, device_id)}.")
            return
        old: Tracklet[PanoramicAnnotation] = self._obs[obs_id]
        if latest is None:
            self._obs[obs_id] = replace(old, status=TrackingStatus.LOST)
        else:
            self._obs[obs_id] = replace(old, status=TrackingStatus.LOST,
                                        roi=latest.roi, annotation=latest.annotation)

    def end_device_track(self, cam_id: int, device_id: int) -> None:
        """The device dropped the track: the observation stays as a LOST anchor and leaves the live
        index."""
        key: DeviceKey = (cam_id, device_id)
        obs_id: ObsId | None = self._live.pop(key, None)
        if obs_id is None or obs_id not in self._obs:
            logger.warning(f"Attempted to end non-live observation {key}.")
            return
        self._obs[obs_id] = replace(self._obs[obs_id], status=TrackingStatus.LOST)

    def retire(self, obs_id: ObsId) -> None:
        """Timed out: mark REMOVED so the next tick deletes it."""
        if obs_id not in self._obs:
            logger.warning(f"Attempted to retire non-existent observation {obs_id}.")
            return
        self._obs[obs_id] = replace(self._obs[obs_id], status=TrackingStatus.REMOVED)

    def remove(self, obs_id: ObsId) -> None:
        """Delete an observation. Releases its world id if it was the last member."""
        tracklet: Tracklet[PanoramicAnnotation] | None = self._obs.pop(obs_id, None)
        if tracklet is None:
            logger.warning(f"Attempted to remove non-existent observation {obs_id}.")
            return
        # Only while the key is still this observation's, not a newer one's
        key: DeviceKey = (tracklet.cam_id, tracklet.device_id)
        if self._live.get(key) == obs_id:
            del self._live[key]
        world_id: int | None = self._world_for.pop(obs_id, None)
        if world_id is None:
            return
        members: set[ObsId] = self._world_members.get(world_id, set())
        members.discard(obs_id)
        if not members:
            self._world_members.pop(world_id, None)
            self.players.remove(world_id)

    def detach(self, obs_id: ObsId) -> int | None:
        """Move one observation out of its world into a new world of its own (given a player slot if
        one is free). Returns the new world id, or None when the observation is unknown or already
        alone."""
        world_id: int | None = self._world_for.get(obs_id)
        if world_id is None or len(self._world_members.get(world_id, ())) < 2:
            return None
        new_world: int = self._next_world_id
        self._next_world_id += 1
        self.players.add(new_world)
        self._world_members[world_id].discard(obs_id)
        self._world_members[new_world] = {obs_id}
        self._world_for[obs_id] = new_world
        self._obs[obs_id] = replace(self._obs[obs_id], world_id=new_world)
        return new_world

    def merge_worlds(self, keep_id: int, drop_id: int) -> bool:
        """Move all observations from `drop_id` into `keep_id`, which survives with a player slot
        if either world had one."""
        if keep_id == drop_id:
            return False
        if keep_id not in self._world_members or drop_id not in self._world_members:
            logger.warning(f"merge_worlds with unknown world id (keep={keep_id}, drop={drop_id}).")
            return False
        for obs_id in self._world_members[drop_id]:
            self._world_for[obs_id] = keep_id
            self._obs[obs_id] = replace(self._obs[obs_id], world_id=keep_id)
            self._world_members[keep_id].add(obs_id)
        del self._world_members[drop_id]
        self.players.merge(keep_id, drop_id)
        return True

    # ── reads ──────────────────────────────────────────────────────────

    def camera_sees_world(self, cam_id: int, world_id: int) -> bool:
        """Whether this camera already actively tracks someone in this world. A cross-camera link or
        collapse refuses such a world; two active views from one camera join only through the
        same-camera collapse (`Seams.collapse_worlds`)."""
        return any(t.cam_id == cam_id and t.is_active for t in self.members(world_id))

    def members(self, world_id: int) -> list[Tracklet[PanoramicAnnotation]]:
        """Every observation in this world."""
        obs_ids: set[ObsId] = self._world_members.get(world_id, set())
        return [self._obs[o] for o in obs_ids if o in self._obs]

    def all(self) -> list[Tracklet[PanoramicAnnotation]]:
        """Every observation, in every world."""
        return list(self._obs.values())

    def world_ids(self) -> list[int]:
        return list(self._world_members.keys())
