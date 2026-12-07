"""LayerCompositor - Composites multiple layer textures with optional LUT color grading."""

from __future__ import annotations

from OpenGL.GL import GL_COLOR_BUFFER_BIT, GL_RGBA16F, glClear, glClearColor

from modules.gl import Fbo, Texture, BlendState
from ..layer_base import LayerBase
from .lut_grade import LutGrade, LutSettings


# ============================================================================
# Layer Implementation
# ============================================================================

class LayerCompositor(LayerBase):
    """Composites multiple layer textures with optional LUT color grading.

    Takes a list of layers, renders their textures to an internal FBO using
    the configured blend mode, then optionally applies a 3D LUT for color grading.
    """

    def __init__(self, layers: list[LayerBase], lut: LutSettings,
                 blend_mode: BlendState.BlendMode = BlendState.BlendMode.ALPHA) -> None:
        """`layers` are composited by their textures, drawn over each other by `blend_mode`; `lut` is the LUT the
        composite is drawn through."""
        self._layers: list[LayerBase] = layers
        self._blend_mode: BlendState.BlendMode = blend_mode

        # Composition FBO (before LUT)
        self._composite_fbo: Fbo = Fbo()

        # The LUT the composite is drawn through
        self._grade: LutGrade = LutGrade(lut)

    @property
    def texture(self) -> Texture:
        """Output texture (composited, before LUT - for chaining)."""
        return self._composite_fbo

    def allocate(self, width: int | None = None, height: int | None = None, internal_format: int | None = None) -> None:
        """Allocate resources."""
        w = width or 1920
        h = height or 1080
        fmt = internal_format or GL_RGBA16F

        self._composite_fbo.allocate(w, h, fmt)
        self._grade.allocate()

    def deallocate(self) -> None:
        """Clean up resources."""
        self._composite_fbo.deallocate()
        self._grade.deallocate()

    def compose(self, entries: list[tuple[Texture, float, bool]]) -> None:
        """Composite (texture, opacity, premultiplied) entries to the internal FBO, in order, each by the blend; a
        premultiplied texture, its color already times its alpha, by the blend's premultiplied form, its opacity on
        all four channels."""
        if not self._composite_fbo.allocated:
            return

        # Begin rendering to composite FBO
        self._composite_fbo.begin()
        glClearColor(0.0, 0.0, 0.0, 0.0)
        glClear(GL_COLOR_BUFFER_BIT)

        BlendState.push()
        for tex, opacity, premultiplied in entries:
            if tex.allocated and opacity > 0:
                BlendState.set_blend_mode(self._blend_mode.premultiplied if premultiplied else self._blend_mode)
                tex.draw(opacity=opacity, premultiplied=premultiplied)

        self._composite_fbo.end()
        BlendState.pop()

    def set_layers(self, layers: list[LayerBase]) -> None:
        self._layers = layers

    def update(self) -> None:
        """Composite all layer textures to internal FBO."""
        self.compose([(layer.texture, 1.0, False) for layer in self._layers if layer.texture.allocated])

    def draw(self) -> None:
        """Draw the composited result with LUT applied."""
        if not self._composite_fbo.allocated:
            return
        self._grade.draw(self._composite_fbo)
