"""The players a camera holds: each frame's crop list, the players the camera picked, made into the message a tracker
hands on (`Tracklet`), so nothing after the camera can tell its players from a PC tracker's."""

from dataclasses import replace

from .pose import CameraCrop
from .tracklet import CameraTracklet, Tracklet, TrackletDict, TrackingStatus

FOUND: tuple[TrackingStatus, ...] = (TrackingStatus.NEW, TrackingStatus.TRACKED)


def named_tracklets(tracklets: list[CameraTracklet], crops: list[CameraCrop]) -> list[CameraTracklet]:
    """The tracklets, each named with the slot of its device id's crop; None for nobody's."""
    slots: dict[int, int] = {crop.device_id: crop.track_id for crop in crops}
    return [replace(tracklet, track_id=slots.get(tracklet.id)) for tracklet in tracklets]


class CameraPlayers:
    """One camera's players by slot, as its crop lists hold them. A slot that comes into the list is a NEW player, at
    its track's box; while its track is detected it is TRACKED there, while it is lost LOST at its last box. A slot that
    leaves the list, or that the list gives to another track, is REMOVED in that frame's players and then gone; its new
    holder is NEW with the next frame. A frame whose list was lost changes nobody. Used on one thread."""

    def __init__(self) -> None:
        self._players: TrackletDict[None] = {}

    def update(self, tracklets: list[CameraTracklet], crops: list[CameraCrop] | None) -> TrackletDict[None]:
        """The players after one frame's tracklets and its crop list."""
        if crops is not None:
            held: dict[int, int] = {crop.track_id: crop.device_id for crop in crops}
            by_id: dict[int, CameraTracklet] = {tracklet.id: tracklet for tracklet in tracklets}
            for slot, player in self._players.items():
                if held.get(slot) != player.device_id:
                    self._players[slot] = replace(player, status=TrackingStatus.REMOVED)
            for slot, device_id in held.items():
                player: Tracklet[None] | None = self._players.get(slot)
                tracklet: CameraTracklet | None = by_id.get(device_id)
                if tracklet is None or (player is not None and player.is_removed):
                    continue
                if player is None:
                    self._players[slot] = replace(Tracklet.from_camera(tracklet), track_id=slot, status=TrackingStatus.NEW)
                elif tracklet.status in FOUND:
                    self._players[slot] = replace(Tracklet.from_camera(tracklet), track_id=slot,
                                                  created_at=player.created_at, status=TrackingStatus.TRACKED)
                else:
                    self._players[slot] = replace(player, status=TrackingStatus.LOST)
        players: TrackletDict[None] = dict(self._players)
        self._players = {slot: player for slot, player in self._players.items() if not player.is_removed}
        return players

    def clear(self) -> None:
        """Nobody held: a new pipeline, or a jump in a recording."""
        self._players = {}
