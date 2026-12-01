"""The picker: which of a camera's tracks are its players. Its functions are plain arithmetic on plain values, so their
source also runs in a Script on the camera.

A slot holds its player's device id and when the player was last found, or None; a camera's slots are by track id. A
track is (device id, age, active, removed, x, y, width, height), its box a fraction of the frame, active while it is
detected. A track's first stamp is that of the frame it first appeared in."""

from typing import NamedTuple


class PlayerGates(NamedTuple):
    """The picker's gates (`PerCamTrackerSettings`), in the order `pick_players` takes them."""
    enter_delay: float
    enter_center: float
    enter_height: float
    enter_bottom: float
    stay_center: float
    stay_height: float


def player_slots(cam_id, max_players):
    """A camera's slots, all free: `max_players` a camera, their track ids counted on from the camera before."""
    return {cam_id * max_players + n: None for n in range(max_players)}


def first_stamps(stamps, tracks, now):
    """Each track's first stamp by its device id, after a frame's tracks, taken at `now`; a removed track's goes."""
    stamps = dict(stamps)
    for device_id, _, _, removed, *_ in tracks:
        if removed:
            stamps.pop(device_id, None)
        else:
            stamps.setdefault(device_id, now)
    return stamps


def pick_players(slots, tracks, stamps, gates, now):
    """The slots after a frame's tracks, taken at `now`, and the track found for each slot. A held player keeps its slot
    until its track is removed, and is found while its track is active inside the stay area. A slot that was free takes
    a track that is active, there for the enter delay by its first stamp, and inside the enter area: the oldest, then the
    one nearest the area's center, then the lowest device id."""
    enter_delay, enter_center, enter_height, enter_bottom, stay_center, stay_height = gates
    picked, found = dict(slots), {}
    by_id = {track[0]: track for track in tracks}
    for slot, held in slots.items():
        track = by_id.get(held[0]) if held is not None else None
        if track is None:
            continue
        _, _, active, removed, x, _, width, height = track
        if removed:
            picked[slot] = None
        elif active and height >= stay_height and abs(x + width / 2 - 0.5) <= stay_center:
            picked[slot] = (track[0], now)
            found[slot] = track
    held_ids = {held[0] for held in slots.values() if held is not None}
    candidates = []
    for track in tracks:
        device_id, age, active, _, x, y, width, height = track
        off_center = abs(x + width / 2 - 0.5)
        if (device_id not in held_ids and active and now - stamps[device_id] >= enter_delay and off_center <= enter_center
                and height >= enter_height and y + height >= 1.0 - enter_bottom):
            candidates.append((-age, off_center, device_id, track))
    candidates.sort(key=lambda candidate: candidate[:3])
    free = [slot for slot, held in slots.items() if held is None]
    for slot, candidate in zip(free, candidates):
        track = candidate[3]
        picked[slot] = (track[0], now)
        found[slot] = track
    return picked, found


def expired_slots(slots, now, timeout):
    """The slots whose player was not found for longer than the stay `timeout` (s)."""
    return [slot for slot, held in slots.items() if held is not None and now - held[1] > timeout]
