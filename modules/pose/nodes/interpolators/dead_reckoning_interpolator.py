"""The dead-reckoning interpolator: the crossing that shows the points where their estimated state puts them.

``set(pose)`` takes the frame's state from the point estimator, ``ImagePoints2D`` and ``ImagePointVelocity2D``,
and keeps the state it replaces; ``update(now)`` carries the points on at constant speed to the tick's time
plus ``output_delay``, at most ``max_horizon`` past the frame's stamp and held there (a limit for outliers: a
tick at the normal delay stays under it), with the previous state
eased out by the ``blend_mode`` so a frame never jumps. A point slower than ``rest_speed`` is not carried on,
one from twice that speed fully, linear between: the speed is the point's in the image over the height of the
frame's box. A point's score is the frame's, with the score shown before the frame eased out by the same blend,
so a score does not step at a frame either. A point without a state on the newest frame is NaN with score 0.0;
one the estimator carries without a measurement is shown, with its score. The tick's time and the ``horizon``
readout are the predict interpolator's (``tick_time``); the readout is the distance before the clamp, so it
shows when ``max_horizon`` is hit.

The tick's pose is the newest frame's with ``ImagePoints2D`` replaced; ``ImagePointVelocity2D`` crosses as the
frame has it, the state's velocity. ``pose_at(time)`` reads the points at any time the same way, without
``output_delay``, the score's blend or the readouts, and without moving the tick's blend.

Thread safety: the base class's lock serializes ``set()`` (the frame's thread) and ``update()`` (the tick's).
"""

from typing import cast

import numpy as np

from ...features import BBox, BBoxElement, ImagePoints2D, ImagePointVelocity2D
from .._utils.array_predict_blend import BlendMode, PointStateBlend
from .base_interpolator import FeatureInterpolatorBase, InterpolatorSettingsBase, TickStep
from .tick_time import HorizonReadout, TickGrid
from ...frame import Frame, replace
from modules.settings import Field


class DeadReckoningInterpolatorSettings(InterpolatorSettingsBase):
    """Configuration for the dead-reckoning interpolator."""
    output_delay: Field[float]     = Field(0.0,   min=0.0, max=0.5, step=0.001, description="Seconds from the tick to the consumer, aimed past the tick's time")
    blend_mode:   Field[BlendMode] = Field(BlendMode.RAMP, description="How a frame's correction is eased in")
    blend:        Field[float]     = Field(0.0,   min=0.0, max=1.0, step=0.001, description="Seconds a correction is spread over (ramp) or its time constant (dampen); 0 = one camera interval")
    max_horizon:  Field[float]     = Field(0.1,   min=0.0, max=1.0, step=0.001, description="Limit for outliers: farthest a point is carried past the newest frame, held there (s)")
    rest_speed:   Field[float]     = Field(0.1,   min=0.0, max=5.0, step=0.01,  description="Speed below which a point is not carried on, fully from twice it (box heights per second)")
    horizon:      Field[float]     = Field(0.0, access=Field.DISPLAY, description="Mean distance from the newest frame to the tick over the last second, before the cap (ms)")


class DeadReckoningInterpolator(FeatureInterpolatorBase[DeadReckoningInterpolatorSettings]):
    """The points' crossing by dead reckoning in the image; see the module docstring."""

    def __init__(self, settings: DeadReckoningInterpolatorSettings) -> None:
        self._grid: TickGrid = TickGrid()
        self._horizon: HorizonReadout = HorizonReadout()
        self._shown_scores: np.ndarray | None = None          # the scores of the last tick
        self._previous_scores: np.ndarray | None = None       # the scores shown before the newest frame
        super().__init__(settings, ImagePoints2D)

    def _create_interpolator(self):
        """The points' state blend; the base's dt-stepping protocol does not apply to it."""
        return PointStateBlend(
            vector_size=ImagePoints2D.length(),
            blend_mode=self.settings.blend_mode,
            blend=self.settings.blend,
            max_horizon=self.settings.max_horizon,
            clamp_range=ImagePoints2D.range()
        )

    def _read_settings(self) -> None:
        previous_interval = self._output_interval
        super()._read_settings()
        blend = cast(PointStateBlend, self._interpolator)
        blend.blend_mode = self.settings.blend_mode
        blend.blend = self.settings.blend
        blend.max_horizon = self.settings.max_horizon
        if self._output_interval != previous_interval:
            self._grid.rescale(previous_interval)

    def set(self, pose: Frame) -> None:
        """Take the frame's state: its points and their velocity in the image. Call at the input rate."""
        points = pose[ImagePoints2D].values
        velocity = pose[ImagePointVelocity2D].values
        rest: float = self.settings.rest_speed
        with np.errstate(invalid='ignore', divide='ignore'):
            speed = np.linalg.norm(velocity, axis=1) / float(pose[BBox][BBoxElement.height])     # box heights per second
            carried = np.clip((speed - rest) / rest, 0.0, 1.0) if rest > 0.0 else np.ones_like(speed)
        with self._lock:
            self._read_settings()
            cast(PointStateBlend, self._interpolator).set_state(points, velocity * carried[:, np.newaxis], pose.timestamp)
            self._previous_scores = self._shown_scores
            self._last_pose = pose

    def update(self, now: float) -> Frame | None:
        """The points where their state puts them at the tick's time (by the step mode) plus ``output_delay``."""
        with self._lock:
            if self._last_pose is None:
                return None
            last_pose = self._last_pose
            self._read_settings()
            blend = cast(PointStateBlend, self._interpolator)
            tick_time = self._grid.time(now, self._output_interval) if self._step == TickStep.FIXED else now
            shown_time: float = tick_time + self.settings.output_delay
            values: np.ndarray = blend.at(shown_time)
            horizon = self._horizon.record(shown_time - blend.fit.timestamp, now)     # before the clamp
            scores = last_pose[ImagePoints2D].scores
            if self._previous_scores is not None and blend.weight > 0.0:
                scores = scores + (self._previous_scores - scores) * blend.weight
            scores = np.where(np.any(np.isnan(values), axis=1), 0.0, scores).astype(np.float32)
            self._shown_scores = scores
        if horizon is not None:
            self.settings.horizon = horizon          # outside the lock: the write calls the settings listeners

        return replace(last_pose, {ImagePoints2D: ImagePoints2D(values.astype(np.float32), scores.copy())})

    def pose_at(self, time: float) -> Frame | None:
        """The points where their state puts them at ``time``, stamped with it; the scores the newest frame's."""
        with self._lock:
            if self._last_pose is None:
                return None
            last_pose = self._last_pose
            values: np.ndarray = cast(PointStateBlend, self._interpolator).value_at(time)
        scores = np.where(np.any(np.isnan(values), axis=1), 0.0, last_pose[ImagePoints2D].scores).astype(np.float32)
        return replace(last_pose, {ImagePoints2D: ImagePoints2D(values.astype(np.float32), scores)}, timestamp=time)

    def reset(self) -> None:
        super().reset()
        with self._lock:
            self._grid.reset()
            self._shown_scores = None
            self._previous_scores = None
