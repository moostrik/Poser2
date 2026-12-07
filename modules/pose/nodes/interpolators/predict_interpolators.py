"""Pose predict interpolators: the crossing that shows a feature where its fit puts it at the time it is shown.

``set(pose)`` adds the frame's values and stamp to a fit on the last ``fit_frames`` frames (linear or quadratic,
``method``) and keeps the fit it replaces; ``update(now)`` evaluates the fit at the tick's time plus
``output_delay`` (the time from the tick to the wall or the screen, which the pipeline cannot see), capped at
``max_horizon`` past the newest stamp, with the previous fit eased out by the ``blend_mode`` so a frame never
jumps. With ``step`` FIXED the tick's time is snapped to a grid of ``output_frequency`` intervals, re-anchored
when the clock drifts more than one interval from it, so the horizon advances by exactly one interval per
tick; MEASURED and CAPPED take the time as passed, ``max_horizon`` being the cap. ``horizon`` reads the mean
distance from the newest stamp to the evaluated time over the last second.

Thread safety: the base class's lock serializes ``set()`` (the frame's thread) and ``update()`` (the tick's).
"""

# Standard library imports
from typing import cast

# Third-party imports
import numpy as np

# Pose imports
from ...features import BaseFeature
from .._utils.array_class import array_class
from .._utils.feature_values import with_values
from .._utils.array_predict import PredictionMethod
from .._utils.array_predict_blend import AnglePredictBlend, BlendMode, PointPredictBlend, PredictBlend
from .base_interpolator import FeatureInterpolatorBase, InterpolatorSettingsBase, TickStep
from .tick_time import HorizonReadout, TickGrid
from ...frame import Frame, replace
from modules.settings import Field


class PredictInterpolatorSettings(InterpolatorSettingsBase):
    """Configuration for the predict interpolator."""
    method:       Field[PredictionMethod] = Field(PredictionMethod.LINEAR, description="The fit: none, linear or quadratic")
    fit_frames:   Field[int]       = Field(3, min=2, max=10, description="Frames the fit spans")
    output_delay: Field[float]     = Field(0.0, min=0.0, max=0.5, step=0.001, description="Seconds from the tick to the consumer, aimed past the tick's time")
    blend_mode:   Field[BlendMode] = Field(BlendMode.RAMP, description="How a frame's correction is eased in")
    blend:        Field[float]     = Field(0.0, min=0.0, max=1.0, step=0.001, description="Seconds a correction is spread over (ramp) or its time constant (dampen); 0 = one camera interval")
    max_horizon:  Field[float]     = Field(0.1, min=0.0, max=1.0, step=0.001, description="Farthest the fit is evaluated past the newest frame (s)")
    horizon:      Field[float]     = Field(0.0, access=Field.DISPLAY, description="Mean distance from the newest frame to the evaluated time over the last second (ms)")


class PredictInterpolator(FeatureInterpolatorBase[PredictInterpolatorSettings]):
    """Pose feature predict interpolator; see the module docstring."""

    def __init__(self, settings: PredictInterpolatorSettings, feature_type: type[BaseFeature]) -> None:
        self._grid: TickGrid = TickGrid()
        self._horizon: HorizonReadout = HorizonReadout()
        super().__init__(settings, feature_type)

    def _create_interpolator(self):
        """The array predict blend for the feature; the base's dt-stepping protocol does not apply to it."""
        interpolator_cls = array_class(self._feature_type, PredictBlend, AnglePredictBlend, PointPredictBlend)
        return interpolator_cls(
            vector_size=self._feature_type.length(),
            method=self.settings.method,
            fit_frames=self.settings.fit_frames,
            blend_mode=self.settings.blend_mode,
            blend=self.settings.blend,
            max_horizon=self.settings.max_horizon,
            clamp_range=self._feature_type.range()
        )

    def _read_settings(self) -> None:
        previous_interval = self._output_interval
        super()._read_settings()
        blend = cast(PredictBlend, self._interpolator)
        blend.fit.method = self.settings.method
        blend.fit.fit_frames = self.settings.fit_frames
        blend.blend_mode = self.settings.blend_mode
        blend.blend = self.settings.blend
        blend.max_horizon = self.settings.max_horizon
        if self._output_interval != previous_interval:
            self._grid.rescale(previous_interval)

    def set(self, pose: Frame) -> None:
        """Add the frame's feature and stamp to the fit. Call at the input rate."""
        feature_data = pose[self._feature_type]
        with self._lock:
            self._read_settings()
            cast(PredictBlend, self._interpolator).set_target(feature_data.values, pose.timestamp)
            self._last_pose = pose

    def update(self, now: float) -> Frame | None:
        """The feature where the fit puts it at the tick's time (by the step mode) plus ``output_delay``."""
        with self._lock:
            if self._last_pose is None:
                return None
            last_pose = self._last_pose
            self._read_settings()
            blend = cast(PredictBlend, self._interpolator)
            time = self._tick_time(now) + self.settings.output_delay
            values: np.ndarray = blend.at(time)
            horizon = self._horizon.record(blend.horizon, now)
        if horizon is not None:
            self.settings.horizon = horizon          # outside the lock: the write calls the settings listeners

        feature_data = last_pose[self._feature_type]
        interpolated_data = with_values(feature_data, values)
        return replace(last_pose, {self._feature_type: interpolated_data})

    def reset(self) -> None:
        super().reset()
        with self._lock:
            self._grid.reset()

    def _tick_time(self, now: float) -> float:
        """The time the tick is for: ``now`` as passed, or with FIXED its place on the grid."""
        return self._grid.time(now, self._output_interval) if self._step == TickStep.FIXED else now
