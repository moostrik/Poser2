"""HD Trio's sequencer states — per-state composition and settings control."""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from pytweening import easeInOutSine, easeInQuint, easeOutQuad, easeOutSine, linear

from modules.board import HasFrames
from modules.pose import MotionTime
from modules import render

from .settings import RenderSettings, HdTrioState, Stage
from .render.chain import ChainLayers

if TYPE_CHECKING:
    from .render.layers import ViewLayer


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _lerp(a: float, b: float, t: float, ease: Callable[[float], float] = linear) -> float:
    return a + (b - a) * ease(t)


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


PREMULTIPLIED: frozenset[ChainLayers] = frozenset({ChainLayers.fluid, ChainLayers.silhouette})     # the layers whose picture is its color times its alpha


# ---------------------------------------------------------------------------
#  Base class
# ---------------------------------------------------------------------------

class StateLayer:
    """Base for per-state orchestration — settings control + composition."""

    def __init__(self, cam_id: int, board: HasFrames, settings: RenderSettings,
                 layers: dict[ChainLayers, render.LayerBase], similarity_scale: Callable[[float], None]) -> None:
        """`similarity_scale` hands the camera's cross-camera response to the render."""
        self.cam_id = cam_id
        self.board: HasFrames = board
        self.settings = settings
        self.layers = layers
        self._similarity_scale: Callable[[float], None] = similarity_scale
        self._start_mt: float = 0.0

    def enter(self) -> None:
        """Called once when this state becomes active."""

    def update(self, progress: float) -> None:
        """Called every frame with state_progress in [0, 1]."""

    def exit(self) -> None:
        """Called once when leaving this state."""

    # -- convenience ----------------------------------------------------------

    def compose(self, entries: list[tuple[ChainLayers, float]]) -> None:
        """Compose (layer, opacity) entries into this camera's LayerCompositor, the fluid's and the silhouette's pictures as premultiplied."""
        composite = cast(render.LayerCompositor, self.layers[ChainLayers.composite])
        composite.compose([
            (self.layers[layer].texture, alpha, layer in PREMULTIPLIED)
            for layer, alpha in entries
            if layer in self.layers
        ])

    def set_geometry_stage(self, stage: Stage) -> None:
        """Select which pipeline stage the view's window reads poses from."""
        cast('ViewLayer', self.layers[ChainLayers.view]).window.set_stage(stage)

    def set_similarity_scale(self, value: float) -> None:
        """Set how strongly other cameras contribute to the fluid and the color mask; it holds until a state sets
        another."""
        self._similarity_scale(value)

    # -- motion time ----------------------------------------------------------

    def mark_motion_time(self) -> None:
        """Snapshot MotionTime as the zero point for `_motion_alpha`."""
        self._start_mt = self._get_motion_time()

    def _motion_alpha(self, threshold: float) -> float:
        """Fraction of `threshold` MotionTime accumulated since enter()."""
        return _clamp((self._get_motion_time() - self._start_mt) / threshold)

    def _get_motion_time(self) -> float:
        pose = self.board.get_frame(Stage.LERP, self.cam_id)
        if pose is None:
            return 0.0
        v = pose[MotionTime].value
        return v if not math.isnan(v) else 0.0


# ---------------------------------------------------------------------------
#  Concrete states
# ---------------------------------------------------------------------------

class WelcomeInState(StateLayer):
    """Attract state fades away, the center pose appears."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.LERP)
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        out_alpha = _fade_out(progress)
        self.compose([
            (ChainLayers.view_pose, easeInOutSine(_fade_in(progress))),
            (ChainLayers.fluid, out_alpha),
            (ChainLayers.silhouette, out_alpha),
        ])


class WelcomeState(StateLayer):
    """Center pose alone, while the welcome is spoken."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.LERP)
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        self.compose([(ChainLayers.view_pose, 1.0)])


class MovementState(StateLayer):
    """"Move and a silhouette appears" — the mask opens up as the visitor moves."""

    def enter(self) -> None:
        self.mark_motion_time()
        self.set_geometry_stage(Stage.LERP)
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        # MotionTime accumulated since enter() before the mask envelope is fully open.
        # Not wall-clock seconds and not the sequencer's state duration — a separate
        # "visitor has moved enough" threshold, so the fade completes on whichever
        # comes first: the state running out or the visitor moving.
        #
        # Opening on progress alone reveals nothing: SimilaritySilhouetteLayer already weights
        # the own-camera slot by AngleMotion, so a motionless visitor stays dark at
        # any alpha. The max() only guarantees no pop into WHITE_POSE.
        motion_time_duration = 6.0
        progress_alpha: float = _fade_in(progress, 0.0, 1.0)
        mask_alpha: float = easeInOutSine(max(progress_alpha, self._motion_alpha(motion_time_duration)))
        self.compose([
            (ChainLayers.view_pose,1.0),
            (ChainLayers.silhouette, mask_alpha),
        ])


class WhitePoseState(StateLayer):
    """Brings in the white example figure. Intro playback starts here (see hd_trio_render.py)."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.LERP)
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        self.compose([
            (ChainLayers.view_pose,1.0),
            (ChainLayers.silhouette, 1.0),
            (ChainLayers.intro_pose, _fade_in(progress)),
        ])


class FluidState(StateLayer):
    """Brings in the fluid, alongside the white example figure."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.LERP)
        self.set_similarity_scale(0.0)
        cast(render.Fluid2DLayer, self.layers[ChainLayers.fluid]).reset()

    def update(self, progress: float) -> None:
        self.compose([
            (ChainLayers.view_pose,1.0),
            (ChainLayers.silhouette, 1.0),
            (ChainLayers.fluid, easeOutSine(_fade_in(progress))),
            (ChainLayers.intro_pose, 1.0),
        ])


class PracticeState(StateLayer):
    """Everything on — the visitor copies the white example."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.LERP)
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        self.compose([
            (ChainLayers.view_pose,1.0),
            (ChainLayers.silhouette, 1.0),
            (ChainLayers.fluid, 1.0),
            (ChainLayers.intro_pose, 1.0),
        ])


class EnjoyInState(StateLayer):
    """Guidance withdraws — center pose and white example fade out."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.SMOOTH)
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        progress_alpha: float = _fade_in(progress, 0.0, 1.0)
        out_alpha = easeOutQuad(1.0 - progress_alpha)
        self.compose([
            (ChainLayers.view_pose,out_alpha),
            (ChainLayers.silhouette, 1.0),
            (ChainLayers.fluid, 1.0),
            (ChainLayers.intro_pose, out_alpha),
        ])


class EnjoyState(StateLayer):
    """The cross-camera response reveals itself — moving in sync starts to show."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.SMOOTH)
        # enter() runs before the layer updates and update() after, so the held
        # value is stated here too — otherwise the transition frame would still
        # carry the previous state's scale.
        self.set_similarity_scale(0.0)

    def update(self, progress: float) -> None:
        self.set_similarity_scale(easeInOutSine(_fade_in(progress, 0.0, 1.0)))
        self.compose([
            (ChainLayers.fluid, 1.0),
            (ChainLayers.silhouette, 1.0),
        ])


class PlayState(StateLayer):
    """Free play — fluid and mask at full cross-camera response."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.SMOOTH)
        self.set_similarity_scale(1.0)

    def update(self, progress: float) -> None:
        self.compose([
            (ChainLayers.fluid, 1.0),
            (ChainLayers.silhouette, 1.0),
        ])


class ConclusionState(StateLayer):
    def enter(self) -> None:
        self.set_geometry_stage(Stage.SMOOTH)
        self.set_similarity_scale(1.0)

    def update(self, progress: float) -> None:

        alpha = _fade_in(progress, 1.0, 0.0)
        fluid_alpha = easeOutSine(alpha)
        mask_alpha = easeInQuint(alpha)

        self.compose([
            (ChainLayers.fluid, fluid_alpha),
            (ChainLayers.silhouette, mask_alpha),
        ])


class BlackoutState(StateLayer):
    def update(self, progress: float) -> None:
        self.compose([])


class OutroState(StateLayer):
    """The sequencer's last cue; the sequencer ends on it, also when it is stopped."""

    def enter(self) -> None:
        self.set_geometry_stage(Stage.SMOOTH)
        self.set_similarity_scale(1.0)

    def update(self, progress: float) -> None:
        alpha = easeInOutSine(_fade_in(progress, 0.0, 1.0))

        self.compose([
            (ChainLayers.fluid, alpha),
            (ChainLayers.silhouette, alpha),
        ])


# ---------------------------------------------------------------------------
#  State registry
# ---------------------------------------------------------------------------

# Must stay total over HdTrioState — render.py falls back to composing nothing
# for a state with no entry here.
STATES: dict[HdTrioState, type[StateLayer]] = {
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
