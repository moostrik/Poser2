"""Draws the per-camera tracker's areas over a camera's image."""

from dataclasses import dataclass

from modules.gl import BlendState, shaders
from modules.tracker import PlayerGates
from modules.utils import Color, Rect
from ...layer_base import LayerBase

PICK_UP: Color = Color(1.0, 1.0, 1.0)       # the colors of a new and of a tracked tracklet (`TrackletDraw`)
HOLD: Color = Color(0.0, 1.0, 0.0)
LINE_WIDTH: float = 0.004                   # a part of the image's height


@dataclass(frozen=True)
class PlayerArea:
    """An area of the picker, fractions of the image: `rect` holds the middle of a box's bottom edge, and a box that
    stands on the image's bottom reaches `top` or higher."""
    rect: Rect
    top: float


def pick_up_area(gates: PlayerGates) -> PlayerArea:
    """Where a newcomer is picked up."""
    return PlayerArea(Rect(0.5 - gates.add_center, 1.0 - gates.add_bottom, 2.0 * gates.add_center, gates.add_bottom),
                      1.0 - gates.add_height)


def hold_area(gates: PlayerGates) -> PlayerArea:
    """Where a player keeps their slot: at any height of the image."""
    return PlayerArea(Rect(0.5 - gates.update_center, 0.0, 2.0 * gates.update_center, 1.0), 1.0 - gates.update_height)


class PlayerAreasDraw(LayerBase):
    """The pick-up area in white and the hold area in green, each an outline and the line its smallest box reaches.
    `gates` and `aspect_ratio`, the image's, are inputs its owner sets."""

    def __init__(self) -> None:
        self.gates: PlayerGates | None = None
        self.aspect_ratio: float = 1.0
        self._outline: shaders.StrokeRect = shaders.StrokeRect()
        self._line: shaders.FillRect = shaders.FillRect()

    def allocate(self, width: int | None = None, height: int | None = None, internal_format: int | None = None) -> None:
        self._outline.allocate()
        self._line.allocate()

    def deallocate(self) -> None:
        self._outline.deallocate()
        self._line.deallocate()

    def update(self) -> None:
        pass

    def draw(self) -> None:
        if self.gates is None:
            return
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        for area, color in ((hold_area(self.gates), HOLD), (pick_up_area(self.gates), PICK_UP)):
            if area.rect.width > 0.0 and area.rect.height > 0.0:
                self._outline.use(area.rect, color, LINE_WIDTH / self.aspect_ratio / area.rect.width, LINE_WIDTH / area.rect.height)
            self._line.use(Rect(area.rect.x, area.top - LINE_WIDTH / 2, area.rect.width, LINE_WIDTH), color)
        BlendState.pop()
