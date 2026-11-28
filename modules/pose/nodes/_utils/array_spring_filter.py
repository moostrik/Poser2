"""Spring filters for arrays: values that follow their targets as a critically damped spring-damper.

The model is ``utils.SpringFilter``'s, a spring-damper per value, with the damping ratio fixed at 1.0, so a value
never overshoots a target that stands still. One number sets it, the follow time ``T``: the time the value runs
behind a target that changes steadily. The natural frequency is ``omega = 2 / T``; a step is covered for 59 %
after ``T`` and for 91 % after ``2 T``.

A step of ``dt`` is the spring's exact solution for a target that stands still over it, so the result does not
depend on the tick rate:

    d = value - target;  c = velocity + omega * d
    value    = target + (d + c * dt) * exp(-omega * dt)
    velocity = (velocity - omega * c * dt) * exp(-omega * dt)

A NaN target is a missing value: the value is NaN and starts again, at rest, at its next target. Not thread-safe.
"""

import math

import numpy as np


class SpringFilter:
    """A critically damped spring-damper per value of a vector; see the module docstring."""

    def __init__(self, vector_size: int, follow_time: float = 0.1, clamp_range: tuple[float, float] | None = None) -> None:
        if vector_size <= 0:
            raise ValueError(f"vector_size must be positive, got {vector_size}")
        if clamp_range is not None and clamp_range[0] >= clamp_range[1]:
            raise ValueError("clamp_range must be (min, max) with min < max")
        self._vector_size: int = vector_size
        self.follow_time: float = follow_time                        # s; 0 follows at once
        self._clamp_range: tuple[float, float] | None = clamp_range
        self._value: np.ndarray = np.full(vector_size, np.nan)
        self._velocity: np.ndarray = np.zeros(vector_size)           # units per second
        self._timestamp: float | None = None

    @property
    def value(self) -> np.ndarray:
        """The followed values (a copy); NaN where a value has no target."""
        return self._value.copy()

    def __call__(self, values: np.ndarray, timestamp: float) -> np.ndarray:
        """The followed values after the targets ``values`` at ``timestamp`` (s)."""
        if values.shape[0] != self._vector_size:
            raise ValueError(f"Expected array of size {self._vector_size}, got {values.shape[0]}")
        dt: float = timestamp - self._timestamp if self._timestamp is not None else 0.0
        self._timestamp = timestamp
        missing = ~np.isfinite(values)
        fresh = ~missing & ~np.isfinite(self._value)

        value, velocity = self._value, self._velocity
        if self.follow_time <= 0.0:
            value, velocity = values, np.zeros(self._vector_size)
        elif dt > 0.0:
            omega: float = 2.0 / self.follow_time
            decay: float = math.exp(-omega * dt)
            with np.errstate(invalid='ignore'):                          # lanes that are NaN are discarded below
                d = self._difference(self._value, values)
                c = self._velocity + omega * d
                value = values + (d + c * dt) * decay
                velocity = (self._velocity - omega * c * dt) * decay
        self._value = self._constrain(np.where(fresh, values, np.where(missing, np.nan, value)))
        self._velocity = np.where(fresh | missing, 0.0, velocity)
        return self.value

    def reset(self) -> None:
        """Forget every value; each starts again at its next target."""
        self._value = np.full(self._vector_size, np.nan)
        self._velocity = np.zeros(self._vector_size)
        self._timestamp = None

    @staticmethod
    def _difference(value: np.ndarray, target: np.ndarray) -> np.ndarray:
        return value - target

    def _constrain(self, values: np.ndarray) -> np.ndarray:
        if self._clamp_range is not None:
            return np.clip(values, self._clamp_range[0], self._clamp_range[1])
        return values


class AngleSpringFilter(SpringFilter):
    """For angles: a value follows the short way round and wraps to [-π, π]."""

    def __init__(self, vector_size: int, follow_time: float = 0.1, clamp_range: tuple[float, float] | None = None) -> None:
        super().__init__(vector_size, follow_time, clamp_range=None)

    @staticmethod
    def _difference(value: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = value - target
        return np.arctan2(np.sin(delta), np.cos(delta))

    def _constrain(self, values: np.ndarray) -> np.ndarray:
        return np.arctan2(np.sin(values), np.cos(values))


class PointSpringFilter(SpringFilter):
    """For 2D points, (x, y) flattened; a point with a NaN coordinate is missing."""

    def __init__(self, vector_size: int, follow_time: float = 0.1, clamp_range: tuple[float, float] | None = None) -> None:
        super().__init__(vector_size * 2, follow_time, clamp_range)
        self._num_points: int = vector_size

    def __call__(self, values: np.ndarray, timestamp: float) -> np.ndarray:
        if values.shape != (self._num_points, 2):
            raise ValueError(f"Expected shape ({self._num_points}, 2), got {values.shape}")
        whole = np.where(np.all(np.isfinite(values), axis=1, keepdims=True), values, np.nan)
        super().__call__(whole.reshape(-1), timestamp)
        return self.value

    @property
    def value(self) -> np.ndarray:
        return self._value.reshape(self._num_points, 2).copy()
