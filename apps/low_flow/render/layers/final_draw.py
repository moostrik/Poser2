"""FinalDraw: low_flow's final picture, the fluid's picture drawn through the flow's LUT at the fluid's blend, into the target
it is given."""

# Local application imports
from modules.gl import BlendState, Texture
from modules.render import Fluid2DLayer, LayerBase, LutGrade, LutSettings


class FinalDraw(LayerBase):
    """The final picture: `fluid`'s picture drawn through the LUT `lut` picks, at the fluid's blend. Holds no texture of its
    own: its texture is the fluid's."""

    def __init__(self, fluid: Fluid2DLayer, lut: LutSettings) -> None:
        self._fluid: Fluid2DLayer = fluid
        self._grade: LutGrade = LutGrade(lut)

    @property
    def texture(self) -> Texture:
        """The fluid's picture, RGB premultiplied, before the LUT."""
        return self._fluid.texture

    def allocate(self, width: int | None = None, height: int | None = None, internal_format: int | None = None) -> None:
        self._grade.allocate()

    def deallocate(self) -> None:
        self._grade.deallocate()

    def update(self) -> None:
        """The fluid's picture is made by the fluid's layer."""

    def draw(self) -> None:
        """The fluid's picture through the LUT, at the fluid's blend."""
        BlendState.push()
        BlendState.set_blend_mode(self._fluid.blend_mode)
        if self.texture.allocated:
            self._grade.draw(self.texture)
        BlendState.pop()
