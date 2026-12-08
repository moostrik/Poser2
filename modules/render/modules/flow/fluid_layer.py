"""The fluid stage: the layer that runs the Navier–Stokes simulation on what the bridges give it.

`FluidInput` is what the app hands it each tick: `dt` and one `Injection` per bridge output the
fluid takes. `FluidOutput` is what it hands out. All hold values only: a texture field holds the
`Fbo`, `SwapFbo` or `Tensor` object itself, never a buffer taken from it. The fluid knows
injections, not cameras.

`FluidLayer` is the shape the 2D and the 3D fluid layer share: it injects each injection at its
weight and steps the fluid on the input's `dt`. Its texture is the final picture, which the composite draws;
the monitors draw its output's `textures`."""

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Annotated

from modules.gl import Texture, BlendState
from modules.flow import TextureKind
from .stage_layer import StageLayer, StageLayerSettings, StageOutput


@dataclass
class Injection:
    """One bridge output as one fluid takes it: the boundary's `velocity`, `density` (the amount) and its
    `color`, `temperature`, the body force's `acceleration` and the 3D bridge's `expansion` from the
    bridge output, at `weight`, 0 to 1, the injection's share of the fluid's velocity, density and temperature, as a layer's weight in a mix. The app
    sets the weight from whatever it reads; the fluid never knows why. Both fluids take the density's `color`; the
    `_z_position`s are the 3D's, and so are `view_span`, the meters one L spans per meter of depth, and `near` and
    `far` (m), the depth range the z positions span: from them the 3D fluid takes z, in true L, to its box at each
    pixel's depth (0 `view_span`: z as it is)."""
    velocity: Texture
    density: Texture
    color: Texture
    temperature: Texture
    acceleration: Texture | None = None
    weight: float = 1.0
    velocity_z_position: Texture | None = None
    density_z_position: Texture | None = None
    temperature_z_position: Texture | None = None
    acceleration_z_position: Texture | None = None
    expansion: Texture | None = None
    expansion_z_position: Texture | None = None
    view_span: float = 0.0
    near: float = 0.0
    far: float = 0.0


@dataclass
class FluidInput:
    """What a fluid takes this tick: `dt`, the render tick's, and its injections."""
    dt: float
    injections: list[Injection] = field(default_factory=list)


@dataclass
class FluidOutput(StageOutput):
    """The fluid stage's textures: `density`, the final picture."""
    density: Annotated[Texture, TextureKind.IMAGE]


class FluidLayerSettings(StageLayerSettings):
    """What the 2D and the 3D fluid layer share; each adds its fluid's group, and its `blend_mode` where its
    panel puts the drawing."""


class FluidLayer(StageLayer[FluidInput, FluidOutput]):
    """The fluid stage's layer. `update` injects each injection (`_inject`) and steps the fluid
    (`_step`); `texture` is the final picture."""

    def __init__(self, settings: FluidLayerSettings) -> None:
        super().__init__(settings)
        self.settings: FluidLayerSettings = settings

    @property
    @abstractmethod
    def texture(self) -> Texture:
        """The final picture: the output's density."""
        ...

    @abstractmethod
    def _inject(self, injection: Injection) -> None:
        """Add the injection's velocity, density and temperature to the fluid at its weight."""

    @abstractmethod
    def _step(self, dt: float) -> None:
        """Advance the fluid one tick."""

    # ========== Processing ==========

    def _update(self) -> None:
        input: FluidInput | None = self._input
        if input is None:
            return

        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        for injection in input.injections:
            if injection.velocity.allocated:      # a bridge that has not stepped yet has nothing to give
                self._inject(injection)
        self._step(input.dt)
        BlendState.pop()

    # ========== Rendering ==========

    @property
    @abstractmethod
    def blend_mode(self) -> BlendState.BlendMode:
        """How the final picture is drawn over the layers drawn before it."""

    def draw(self) -> None:
        BlendState.push()
        BlendState.set_blend_mode(self.blend_mode)
        if self.texture.allocated:
            self.texture.draw()
        BlendState.pop()
