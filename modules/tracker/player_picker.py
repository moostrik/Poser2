"""The picker: which of a camera's tracks are its players. Its functions are plain arithmetic on plain values, so their
source also runs in a Script on the camera.

A slot holds its player's device id and when the player was last found, or None; a camera's slots are by track id. A
track is (device id, age, active, removed, x, y, width, height), its box a fraction of the frame, active while it is
detected."""

from typing import NamedTuple


class PlayerGates(NamedTuple):
    """The picker's thresholds (`PerCamTrackerSettings`), in the order `pick_players` takes them."""
    age: float
    add_center: float
    update_center: float
    add_height: float
    update_height: float
    add_bottom: float


def player_slots(cam_id, max_players):
    """A camera's slots, all free: `max_players` a camera, their track ids counted on from the camera before."""
    return {cam_id * max_players + n: None for n in range(max_players)}


def pick_players(slots, tracks, gates, now):
    """The slots after a frame's tracks, taken at `now`, and the track found for each slot. A held player keeps its slot
    until its track is removed, and is found while its track is active inside the hold area. A slot that was free takes
    a track that is active, old enough and inside the pick-up area: the oldest, then the one nearest the area's center,
    then the lowest device id."""
    min_age, add_center, update_center, add_height, update_height, add_bottom = gates
    picked, found = dict(slots), {}
    by_id = {track[0]: track for track in tracks}
    for slot, held in slots.items():
        track = by_id.get(held[0]) if held is not None else None
        if track is None:
            continue
        _, _, active, removed, x, _, width, height = track
        if removed:
            picked[slot] = None
        elif active and height >= update_height and abs(x + width / 2 - 0.5) <= update_center:
            picked[slot] = (track[0], now)
            found[slot] = track
    held_ids = {held[0] for held in slots.values() if held is not None}
    candidates = []
    for track in tracks:
        device_id, age, active, _, x, y, width, height = track
        off_center = abs(x + width / 2 - 0.5)
        if (device_id not in held_ids and active and age > min_age and off_center <= add_center and height >= add_height
                and y + height >= 1.0 - add_bottom):
            candidates.append((-age, off_center, device_id, track))
    candidates.sort(key=lambda candidate: candidate[:3])
    free = [slot for slot, held in slots.items() if held is None]
    for slot, candidate in zip(free, candidates):
        track = candidate[3]
        picked[slot] = (track[0], now)
        found[slot] = track
    return picked, found


def expired_slots(slots, now, lost_timeout):
    """The slots whose player was not found for longer than `lost_timeout` seconds."""
    return [slot for slot, held in slots.items() if held is not None and now - held[1] > lost_timeout]
