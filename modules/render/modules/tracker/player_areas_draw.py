"""Draws the player selector's areas over a camera's image."""

from dataclasses import dataclass

from modules.gl import BlendState, shaders
from modules.perception import PlayerGates
from modules.utils import Color, Rect
from ...layer_base import LayerBase

WHITE: Color = Color(1.0, 1.0, 1.0)
LINE_WIDTH: float = 0.002                   # a part of the image's height
DASH: float = 0.012                         # a dash's length, a part of the image's height
PLAYER_ASPECT: float = 0.4                  # a standing player's width, of their height


@dataclass(frozen=True)
class PlayerArea:
    """An area of the player selector, fractions of the image: `rect` holds the middle of a box's bottom edge, and `box` is the
    smallest box, a standing player's in the image's center."""
    rect: Rect
    box: Rect


def enter_area(gates: PlayerGates, aspect_ratio: float) -> PlayerArea:
    """Where a track becomes a player, in an image of `aspect_ratio`."""
    return PlayerArea(Rect(0.5 - gates.enter_center, 1.0 - gates.enter_bottom, 2.0 * gates.enter_center, gates.enter_bottom),
                      _centered_box(gates.enter_height, aspect_ratio))


def stay_area(gates: PlayerGates, aspect_ratio: float) -> PlayerArea:
    """Where a player stays one, in an image of `aspect_ratio`: at any height."""
    return PlayerArea(Rect(0.5 - gates.stay_center, 0.0, 2.0 * gates.stay_center, 1.0),
                      _centered_box(gates.stay_height, aspect_ratio))


def _centered_box(height: float, aspect_ratio: float) -> Rect:
    """A standing player's box in the image's center."""
    width: float = PLAYER_ASPECT * height / aspect_ratio
    return Rect(0.5 - width / 2.0, 0.5 - height / 2.0, width, height)


class PlayerAreasDraw(LayerBase):
    """The enter area in white and the stay area in dashed white, each an outline and the outline of its smallest box.
    `gates` and `aspect_ratio`, the image's, are inputs its owner sets."""

    def __init__(self) -> None:
        self.gates: PlayerGates | None = None
        self.aspect_ratio: float = 1.0
        self._outline: shaders.StrokeRect = shaders.StrokeRect()

    def allocate(self, width: int | None = None, height: int | None = None, internal_format: int | None = None) -> None:
        self._outline.allocate()

    def deallocate(self) -> None:
        self._outline.deallocate()

    def update(self) -> None:
        pass

    def draw(self) -> None:
        if self.gates is None:
            return
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        for area, dash in ((stay_area(self.gates, self.aspect_ratio), DASH), (enter_area(self.gates, self.aspect_ratio), 0.0)):
            for rect in (area.rect, area.box):
                if rect.width > 0.0 and rect.height > 0.0:
                    width, height = rect.width * self.aspect_ratio, rect.height         # parts of the image's height
                    self._outline.use(rect, WHITE, LINE_WIDTH / width, LINE_WIDTH / height, dash / width, dash / height)
        BlendState.pop()
