"""HD Trio's sequencer states in the render: each composes the final picture and sets the similarity scale."""

from collections.abc import Callable
from typing import cast

from pytweening import easeInOutSine, easeInQuint, easeOutQuad, easeOutSine, linear

from modules import render

from ..settings import HdTrioState
from .chain import ChainLayers


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _fade_in(progress: float, start: float = 0.0, end: float = 1.0,
             ease: Callable[[float], float] = linear) -> float:
    """Ramp 0→1 over [start, end] of state progress."""
    if end == start:
        return 1.0 if progress >= start else 0.0
    return ease(_clamp((progress - start) / (end - start)))


def _fade_out(progress: float, start: float = 0.0, end: float = 1.0,
              ease: Callable[[float], float] = linear) -> float:
    """Ramp 1→0 over [start, end] of state progress."""
    return 1.0 - _fade_in(progress, start, end, ease)


PREMULTIPLIED: frozenset[ChainLayers] = frozenset({ChainLayers.fluid, ChainLayers.similarity})     # the layers whose picture is its color times its alpha


# ---------------------------------------------------------------------------
#  Base class
# ---------------------------------------------------------------------------

class RenderState:
    """A sequencer state on one camera's screen: it composes the final picture from the chain's layers and sets the
    similarity scale. `motion_time` is the player's `MotionTime`, which the render reads at its pose stage."""

    def __init__(self, cam_id: int, layers: dict[ChainLayers, render.LayerBase], similarity_scale: Callable[[float], None]) -> None:
        """`similarity_scale` hands the camera's similarity scale to the render."""
        self.cam_id = cam_id
        self.layers = layers
        self._similarity_scale: Callable[[float], None] = similarity_scale
        self._start_motion_time: float = 0.0

    def enter(self, motion_time: float) -> None:
        """Called once when this state becomes active."""

    def update(self, progress: float, motion_time: float) -> None:
        """Called every tick with state_progress in [0, 1]."""

    def exit(self) -> None:
        """Called once when leaving this state."""

    # -- convenience ----------------------------------------------------------

    def compose(self, entries: list[tuple[ChainLayers, float]]) -> None:
        """Compose (layer, opacity) entries into this camera's LayerCompositor, the fluid's and the similarity's pictures as premultiplied."""
        composite = cast(render.LayerCompositor, self.layers[ChainLayers.composite])
        composite.compose([
            (self.layers[layer].texture, alpha, layer in PREMULTIPLIED)
            for layer, alpha in entries
            if layer in self.layers
        ])

    def set_similarity_scale(self, value: float) -> None:
        """Set how strongly other cameras contribute to the fluid and the similarity; it holds until a state sets
        another."""
        self._similarity_scale(value)

    # -- motion time ----------------------------------------------------------

    def mark_motion_time(self, motion_time: float) -> None:
        """Take `motion_time` as the zero point for `_motion_alpha`."""
        self._start_motion_time = motion_time

    def _motion_alpha(self, motion_time: float, threshold: float) -> float:
        """Fraction of `threshold` MotionTime accumulated since `mark_motion_time`."""
        return _clamp((motion_time - self._start_motion_time) / threshold)


# ---------------------------------------------------------------------------
#  Concrete states
# ---------------------------------------------------------------------------

class WelcomeInState(RenderState):
    """Attract state fades away, the figure appears."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        out_alpha = _fade_out(progress)
        self.compose([
            (ChainLayers.figure, easeInOutSine(_fade_in(progress))),
            (ChainLayers.fluid, out_alpha),
            (ChainLayers.similarity, out_alpha),
        ])


class WelcomeState(RenderState):
    """Center pose alone, while the welcome is spoken."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        self.compose([(ChainLayers.figure, 1.0)])


class MovementState(RenderState):
    """"Move and a silhouette appears" — the similarity opens up as the visitor moves."""

    def enter(self, motion_time: float) -> None:
        self.mark_motion_time(motion_time)
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        # MotionTime accumulated since enter() before the mask envelope is fully open.
        # Not wall-clock seconds and not the sequencer's state duration — a separate
        # "visitor has moved enough" threshold, so the fade completes on whichever
        # comes first: the state running out or the visitor moving.
        #
        # Opening on progress alone reveals nothing: SimilarityLayer already weights
        # the own-camera slot by AngleMotion, so a motionless visitor stays dark at
        # any alpha. The max() only guarantees no pop into WHITE_POSE.
        motion_time_duration = 6.0
        progress_alpha: float = _fade_in(progress, 0.0, 1.0)
        mask_alpha: float = easeInOutSine(max(progress_alpha, self._motion_alpha(motion_time, motion_time_duration)))
        self.compose([
            (ChainLayers.figure,1.0),
            (ChainLayers.similarity, mask_alpha),
        ])


class WhitePoseState(RenderState):
    """Brings in the white example figure, which starts playing here (`intro.py`)."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        self.compose([
            (ChainLayers.figure,1.0),
            (ChainLayers.similarity, 1.0),
            (ChainLayers.intro_figure, _fade_in(progress)),
        ])


class FluidState(RenderState):
    """Brings in the fluid, alongside the white example figure."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(0.0)
        cast(render.Fluid2DLayer, self.layers[ChainLayers.fluid]).reset()

    def update(self, progress: float, motion_time: float) -> None:
        self.compose([
            (ChainLayers.figure,1.0),
            (ChainLayers.similarity, 1.0),
            (ChainLayers.fluid, easeOutSine(_fade_in(progress))),
            (ChainLayers.intro_figure, 1.0),
        ])


class PracticeState(RenderState):
    """Everything on — the visitor copies the white example."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        self.compose([
            (ChainLayers.figure,1.0),
            (ChainLayers.similarity, 1.0),
            (ChainLayers.fluid, 1.0),
            (ChainLayers.intro_figure, 1.0),
        ])


class EnjoyInState(RenderState):
    """Guidance withdraws — the figure and the intro figure fade out."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        progress_alpha: float = _fade_in(progress, 0.0, 1.0)
        out_alpha = easeOutQuad(1.0 - progress_alpha)
        self.compose([
            (ChainLayers.figure,out_alpha),
            (ChainLayers.similarity, 1.0),
            (ChainLayers.fluid, 1.0),
            (ChainLayers.intro_figure, out_alpha),
        ])


class EnjoyState(RenderState):
    """The cross-camera response reveals itself — moving in sync starts to show."""

    def enter(self, motion_time: float) -> None:
        # enter() runs before the layer updates and update() after, so the held
        # value is stated here too — otherwise the transition frame would still
        # carry the previous state's scale.
        self.set_similarity_scale(0.0)

    def update(self, progress: float, motion_time: float) -> None:
        self.set_similarity_scale(easeInOutSine(_fade_in(progress, 0.0, 1.0)))
        self.compose([
            (ChainLayers.fluid, 1.0),
            (ChainLayers.similarity, 1.0),
        ])


class PlayState(RenderState):
    """Free play — fluid and mask at full cross-camera response."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(1.0)

    def update(self, progress: float, motion_time: float) -> None:
        self.compose([
            (ChainLayers.fluid, 1.0),
            (ChainLayers.similarity, 1.0),
        ])


class ConclusionState(RenderState):
    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(1.0)

    def update(self, progress: float, motion_time: float) -> None:

        alpha = _fade_in(progress, 1.0, 0.0)
        fluid_alpha = easeOutSine(alpha)
        mask_alpha = easeInQuint(alpha)

        self.compose([
            (ChainLayers.fluid, fluid_alpha),
            (ChainLayers.similarity, mask_alpha),
        ])


class BlackoutState(RenderState):
    def update(self, progress: float, motion_time: float) -> None:
        self.compose([])


class OutroState(RenderState):
    """The sequencer's last cue; the sequencer ends on it, also when it is stopped."""

    def enter(self, motion_time: float) -> None:
        self.set_similarity_scale(1.0)

    def update(self, progress: float, motion_time: float) -> None:
        alpha = easeInOutSine(_fade_in(progress, 0.0, 1.0))

        self.compose([
            (ChainLayers.fluid, alpha),
            (ChainLayers.similarity, alpha),
        ])


# ---------------------------------------------------------------------------
#  State registry
# ---------------------------------------------------------------------------

# Must stay total over HdTrioState — `HdTrioRender` falls back to composing nothing
# for a state with no entry here.
STATES: dict[HdTrioState, type[RenderState]] = {
    HdTrioState.WELCOME_IN: WelcomeInState,
    HdTrioState.WELCOME:    WelcomeState,
    HdTrioState.MOVEMENT:   MovementState,
    HdTrioState.WHITE_POSE: WhitePoseState,
    HdTrioState.FLUID:      FluidState,
    HdTrioState.PRACTICE:   PracticeState,
    HdTrioState.ENJOY_IN:   EnjoyInState,
    HdTrioState.ENJOY:      EnjoyState,
    HdTrioState.PLAY:       PlayState,
    HdTrioState.CONCLUSION: ConclusionState,
    HdTrioState.BLACKOUT:   BlackoutState,
    HdTrioState.OUTRO:      OutroState,
}
