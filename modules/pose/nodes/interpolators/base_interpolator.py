"""Base class for pose feature interpolators with common infrastructure.

Provides shared functionality for both chase and lerp interpolators:
- Feature class registry and validation
- Thread-safe pose management
- The settings read at each frame and tick

Thread Safety:
--------------
Uses a lock to serialize all access, preventing concurrent set_target() and update() calls.
"""

# Standard library imports
from abc import ABC, abstractmethod
from enum import IntEnum
from threading import Lock
from typing import TypeVar, Generic, Protocol

# Third-party imports
import numpy as np

# Pose imports
from ...features import BaseFeature
from .._utils.feature_values import with_values
from ..nodes import InterpolatorNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class TickStep(IntEnum):
    """How far an interpolator advances on a tick."""
    FIXED    = 0     # one output interval, whenever the tick comes: steady on a regular output clock
    MEASURED = 1     # the time since the previous tick: a late tick moves further, a stall all the way
    CAPPED   = 2     # the time since the previous tick, at most one input frame: a stall moves one frame


class InterpolatorSettingsBase(BaseSettings):
    """Base config for interpolators: the input rate (the horizon the chase aims at), the output rate of a fixed
    step and the step mode."""
    input_frequency:  Field[float] = Field(30.0, access=Field.INIT, description="Rate of the poses coming in (Hz)")
    output_frequency: Field[float] = Field(60.0, description="Rate of the ticks going out (Hz)")
    step: Field[TickStep] = Field(TickStep.FIXED, description="A tick's step: one output interval, the time since the previous tick, or that capped at one input frame")


# Generic type variable for settings
SettingsType = TypeVar('SettingsType', bound=InterpolatorSettingsBase)


class InterpolatorProtocol(Protocol):
    """Protocol defining the interface for interpolator classes."""

    def set_target(self, values: np.ndarray) -> None:
        """Set new target values."""
        ...

    def update(self, dt: float) -> None:
        """Update interpolated values by time delta."""
        ...

    @property
    def value(self) -> np.ndarray:
        """Get current interpolated values."""
        ...

    def reset(self) -> None:
        """Reset interpolator state."""
        ...


class FeatureInterpolatorBase(InterpolatorNode, ABC, Generic[SettingsType]):
    """Base class for pose feature interpolators."""

    def __init__(self, settings: SettingsType, feature_type: type[BaseFeature]):
        """Initialize the feature interpolator."""
        self.settings: SettingsType = settings
        self._feature_type: type[BaseFeature] = feature_type
        self._lock: Lock = Lock()
        self._last_pose: Frame | None = None
        self._last_now: float | None = None                           # the previous tick's stamp; None before the first
        self._max_dt: float = 1.0 / settings.input_frequency          # one input frame: the cap of a CAPPED step
        self._step: TickStep = TickStep(int(settings.step))
        self._output_interval: float = 1.0 / settings.output_frequency
        self._interpolator: InterpolatorProtocol = self._create_interpolator()

    @abstractmethod
    def _create_interpolator(self) -> InterpolatorProtocol:
        """Create the underlying interpolator instance."""
        pass

    def _read_settings(self) -> None:
        """Read the settings a frame or a tick uses, under the lock, at each ``set`` and ``update``; subclasses
        extend it with their interpolator's."""
        self._step = TickStep(int(self.settings.step))
        self._output_interval = 1.0 / self.settings.output_frequency

    def _dt(self, now: float) -> float:
        """The step of the tick ``now`` by the step mode; records the tick for the next."""
        previous, self._last_now = self._last_now, now
        if self._step == TickStep.FIXED:
            return self._output_interval
        if previous is None:                                           # the first tick after a set or a reset
            return 0.0                                                 # moves nothing: the target was taken at once
        dt = now - previous
        return min(dt, self._max_dt) if self._step == TickStep.CAPPED else dt

    @property
    def feature_type(self) -> type[BaseFeature]:
        """Return the feature type this interpolator processes."""
        return self._feature_type

    def set(self, pose: Frame) -> None:
        """Set target from pose. Call at input frequency (e.g., 30 FPS)."""
        feature_data = pose[self._feature_type]

        with self._lock:
            self._read_settings()
            self._interpolator.set_target(feature_data.values)
            self._last_pose = pose

    def update(self, now: float) -> Frame | None:
        """The interpolated pose at the tick ``now``, advanced by the step of the settings' ``step`` mode: one output
        interval (FIXED), the time since the previous tick (MEASURED) or that capped at one input frame (CAPPED).
        Call on the output clock.

        Returns:
            Interpolated pose, or None if set() has not been called yet.
        """
        with self._lock:
            if self._last_pose is None:
                return None
            last_pose = self._last_pose

            self._read_settings()
            self._interpolator.update(self._dt(now))
            interpolated_values: np.ndarray = self._interpolator.value

        feature_data = last_pose[self._feature_type]
        return replace(last_pose, {self._feature_type: with_values(feature_data, interpolated_values)})

    def reset(self) -> None:
        """Reset the interpolator's internal state."""
        with self._lock:
            self._last_pose = None
            self._last_now = None
            self._interpolator.reset()