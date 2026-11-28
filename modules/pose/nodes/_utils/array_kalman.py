"""Constant-velocity Kalman filters over an array of values, vectorized in numpy."""

import math
from enum import IntEnum

import numpy as np

PRESENCE_TIME: float = 0.2          # s; time constant of the low-pass on the detector's confidence: a point's presence
BOX_SIZE_TIME: float = 0.5         # s; time constant of the low-pass on the box's size, so its jitter stays out
START_SPEED_TIME: float = 0.5       # s; a new point's speed is unknown up to the motion level times this
RISE_TIME: float = 0.05             # s; time constant of the level's rise toward the motion level
FALL_TIME: float = 0.3              # s; time constant of the level's fall toward the rest level
NIS_TIME: float = 0.15              # s; fading memory of the averaged normalized innovation squared
NIS_LOW: float = 2.0                # averaged NIS per degree of freedom (expected 1) up to which the target is the rest level
NIS_HIGH: float = 4.0               # averaged NIS per degree of freedom from which the target is the motion level
BIAS_TIME: float = 1.0 / (2.0 * math.pi * 1.0)    # s; low-pass on the normalized innovation: a 1 Hz cutoff
BIAS_LOW: float = 2.6               # standard deviations of the low-passed innovation up to which the target is the rest level
BIAS_HIGH: float = 5.2              # standard deviations of the low-passed innovation from which the target is the motion level


class Adaptation(IntEnum):
    """What moves a point's expected acceleration between the rest level and the motion level."""
    OFF  = 0        # nothing: the rest level always, the plain filter
    NIS  = 1        # how far the filter misses against how far it expects to: the normalized innovation squared
    BIAS = 2        # whether its misses keep pointing one way: the low-passed normalized innovation


class Kalman:
    """One independent constant-velocity Kalman filter per value: state [position, velocity], its 2x2
    covariance kept as three arrays.

        predict(dt):    p += v * dt;  P = F P F' + Q,  Q = var_a * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]
        update(z, r):   y = z - p;  S = P00 + r;  K = [P00, P01] / S;  [p, v] += K * y;  P = (I - K H) P

    with ``dt`` the true time between the samples' stamps and ``var_a`` the variance of a white-noise
    acceleration. A NaN in ``z`` is a missing measurement: that value is only predicted. A value seen for the
    first time, or first after ``clear``, starts at the measurement with velocity 0. A state lives until
    ``clear`` takes it: the filter forgets none by itself.
    """

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError("size must be positive.")
        self._size: int = size
        self._p: np.ndarray = np.full(size, np.nan)                  # position; NaN = no state
        self._v: np.ndarray = np.zeros(size)                         # velocity (units per second)
        self._p00: np.ndarray = np.zeros(size)
        self._p01: np.ndarray = np.zeros(size)
        self._p11: np.ndarray = np.zeros(size)
        self._innovation: np.ndarray = np.full(size, np.nan)
        self._innovation_variance: np.ndarray = np.full(size, np.nan)
        self._gain: np.ndarray = np.full(size, np.nan)

    def predict(self, dt: float, sigma_a: float | np.ndarray) -> None:
        """Carry every state ``dt`` seconds on; ``sigma_a`` is the acceleration's standard deviation, one for
        all values or one per value."""
        if dt <= 0.0:
            return
        var_a = np.square(sigma_a)
        dt2: float = dt * dt
        self._p = self._p + self._v * dt
        self._p00 = self._p00 + 2.0 * dt * self._p01 + dt2 * self._p11 + var_a * (dt2 * dt2 / 4.0)
        self._p01 = self._p01 + dt * self._p11 + var_a * (dt2 * dt / 2.0)
        self._p11 = self._p11 + var_a * dt2

    def update(self, z: np.ndarray, r: float | np.ndarray, start_velocity_variance: float | np.ndarray) -> None:
        """Correct every state with its measurement ``z`` of variance ``r``; NaN in ``z`` (or no finite ``r``)
        is a missing measurement. A value without a state starts at ``z`` with covariance
        ``diag(r, start_velocity_variance)``."""
        if z.shape[0] != self._size:
            raise ValueError(f"Expected array of size {self._size}, got {z.shape[0]}")
        r = np.broadcast_to(np.asarray(r, dtype=float), z.shape)
        valid = np.isfinite(z) & np.isfinite(r)
        has_state = np.isfinite(self._p)
        both = valid & has_state
        fresh = valid & ~has_state

        with np.errstate(invalid='ignore', divide='ignore'):          # lanes that are NaN are discarded by the masks
            y = z - self._p
            s = self._p00 + r
            k0 = self._p00 / s
            k1 = self._p01 / s
            p00 = (1.0 - k0) * self._p00
            p01 = (1.0 - k0) * self._p01
            p11 = self._p11 - k1 * self._p01
            self._p = np.where(both, self._p + k0 * y, np.where(fresh, z, self._p))
            self._v = np.where(both, self._v + k1 * y, np.where(fresh, 0.0, self._v))
        self._p00 = np.where(both, p00, np.where(fresh, r, self._p00))
        self._p01 = np.where(both, p01, np.where(fresh, 0.0, self._p01))
        self._p11 = np.where(both, p11, np.where(fresh, start_velocity_variance, self._p11))
        self._innovation = np.where(both, y, np.nan)
        self._innovation_variance = np.where(both, s, np.nan)
        self._gain = np.where(both, k0, np.nan)

    def reset(self) -> None:
        """Forget every state."""
        self.clear(np.ones(self._size, dtype=bool))

    def clear(self, lanes: np.ndarray) -> None:
        """Forget the state of the values ``lanes`` marks."""
        self._p = np.where(lanes, np.nan, self._p)
        self._v = np.where(lanes, 0.0, self._v)
        self._p00 = np.where(lanes, 0.0, self._p00)
        self._p01 = np.where(lanes, 0.0, self._p01)
        self._p11 = np.where(lanes, 0.0, self._p11)

    @property
    def position(self) -> np.ndarray:
        """The estimated positions (a copy); NaN where a value has no state."""
        return self._p.copy()

    @property
    def velocity(self) -> np.ndarray:
        """The estimated velocities, units per second (a copy); NaN where a value has no state."""
        return np.where(np.isfinite(self._p), self._v, np.nan)

    @property
    def position_variance(self) -> np.ndarray:
        """The variance of the estimated positions; NaN where a value has no state."""
        return np.where(np.isfinite(self._p), self._p00, np.nan)

    @property
    def innovation(self) -> np.ndarray:
        """The last update's ``z - p`` from before the correction; NaN where it had no measurement or no state."""
        return self._innovation

    @property
    def innovation_variance(self) -> np.ndarray:
        """The last update's ``P00 + r`` from before the correction; NaN as the innovation."""
        return self._innovation_variance

    @property
    def gain(self) -> np.ndarray:
        """The last update's position gain ``P00 / S``, 0 to 1; NaN as the innovation."""
        return self._gain


class PointKalman:
    """Kalman filters for 2D points in image coordinates, their noise counted in the size of the player's box.

    ``s`` is the box's width for x and its height for y, each low-passed over ``BOX_SIZE_TIME``:

        measurement variance   r       = (jitter * s)^2 / score
        acceleration           sigma_a = level * s

    with ``jitter`` the jitter of a still player as a fraction of the box and the level in box sizes per second
    squared. A point that is NaN or has no score is missing, and so is every point of a frame without a box.

    A point's score is its presence times its certainty:

        presence  = the measurements' scores, low-passed over ``PRESENCE_TIME``; held while the point is missing
        certainty = 1 - (deviation / max_deviation)^2, 0 to 1

    with the deviation the larger of the position's standard deviations in x and y, each as a fraction of ``s``.
    A point whose certainty reaches 0 is lost: its state is cleared and it starts again at its next measurement.

    The level is kept per point, for its x and y together, between ``rest_level`` and ``motion_level``. Every
    frame it moves in the log domain toward a target, over ``RISE_TIME`` when the target is above it and over
    ``FALL_TIME`` when below:

        target = rest_level^(1 - u) * motion_level^u,   u = clamp((statistic - low) / (high - low), 0, 1)

    with the statistic the ``adaptation`` names, from the innovation ``y`` and its variance ``S`` of each update:

        OFF     none: the rest level always
        NIS     (y_x^2 / S_x + y_y^2 / S_y) / 2, averaged with a fading memory of ``NIS_TIME``, between
                ``NIS_LOW`` and ``NIS_HIGH``
        BIAS    y / sqrt(S) per coordinate, low-passed over ``BIAS_TIME``, the larger of |x| and |y| counted in
                the standard deviation that has for white innovations, sqrt(w / (2 - w)) with w the weight of a
                new sample, between ``BIAS_LOW`` and ``BIAS_HIGH``

    On a missing measurement the statistic and the level hold.
    """

    def __init__(self, num_points: int, jitter: float = 0.005, rest_level: float = 0.1, motion_level: float = 5.0,
                 max_deviation: float = 0.05, adaptation: Adaptation = Adaptation.OFF) -> None:
        self._num_points: int = num_points
        self.adaptation: Adaptation = adaptation
        self.jitter: float = jitter                                  # fraction of the box
        self.rest_level: float = rest_level                          # box sizes per second squared
        self.motion_level: float = motion_level                      # box sizes per second squared
        self.max_deviation: float = max_deviation                    # fraction of the box
        self._filter: Kalman = Kalman(num_points * 2)
        self._presence: np.ndarray = np.zeros(num_points)            # the low-passed scores
        self._size: np.ndarray | None = None                         # the low-passed box size [width, height]
        self._timestamp: float | None = None
        self._level: np.ndarray = np.full(num_points, rest_level)    # per point, box sizes per second squared
        self._nis: np.ndarray = np.ones(num_points)                  # the averaged NIS per degree of freedom
        self._bias: np.ndarray = np.zeros((num_points, 2))           # the low-passed normalized innovation

    def update(self, points: np.ndarray, scores: np.ndarray, size: np.ndarray, timestamp: float) -> None:
        """Add a frame's points (n, 2) in image coordinates with their scores (n,), the box's ``size``
        [width, height] in image units and the frame's stamp."""
        if points.shape != (self._num_points, 2):
            raise ValueError(f"Expected shape ({self._num_points}, 2), got {points.shape}")
        dt: float = 0.0 if self._timestamp is None else timestamp - self._timestamp
        self._timestamp = timestamp

        has_box: bool = bool(np.all(np.isfinite(size)) and np.all(size > 0.0))
        if has_box:
            if self._size is None or dt <= 0.0:
                self._size = np.asarray(size, dtype=float).copy() if self._size is None else self._size
            else:
                self._size = self._size + (1.0 - math.exp(-dt / BOX_SIZE_TIME)) * (size - self._size)
        if self._size is None:
            return                                                       # no box yet: no state to carry on

        low, high = self.rest_level, max(self.rest_level, self.motion_level)
        self._level = np.full(self._num_points, low) if self.adaptation == Adaptation.OFF else np.clip(self._level, low, high)

        s = np.tile(self._size, self._num_points)                        # per value: x by the width, y by the height
        had_state = self._has_state()
        self._filter.predict(dt, np.repeat(self._level, 2) * s)

        with np.errstate(invalid='ignore', divide='ignore'):
            measured = has_box & np.all(np.isfinite(points), axis=1) & (scores > 0.0)
            z = np.where(measured[:, np.newaxis], points, np.nan).reshape(-1)
            r = np.square(self.jitter * s) / np.repeat(np.where(measured, scores, np.nan), 2)
        self._filter.update(z, r, np.square(self.motion_level * START_SPEED_TIME * s))

        keep: float = math.exp(-dt / PRESENCE_TIME) if dt > 0.0 else 1.0
        followed = scores + keep * (self._presence - scores)
        self._presence = np.where(measured, np.where(had_state, followed, scores), self._presence)
        lost = self._has_state() & (self.certainty <= 0.0)
        self._filter.clear(np.repeat(lost, 2))
        self._presence = np.where(lost, 0.0, self._presence)
        self._adapt(dt, low, high)

    def _has_state(self) -> np.ndarray:
        return np.all(np.isfinite(self._filter.position.reshape(self._num_points, 2)), axis=1)

    def _adapt(self, dt: float, low: float, high: float) -> None:
        """Both statistics from the update's innovations, and the level moved by the one the adaptation names."""
        stateless = ~self._has_state()
        self._level = np.where(stateless, low, self._level)              # a point that starts again starts at rest
        self._nis = np.where(stateless, 1.0, self._nis)
        self._bias = np.where(stateless[:, np.newaxis], 0.0, self._bias)
        if dt <= 0.0:
            return
        with np.errstate(invalid='ignore', divide='ignore'):
            normalized = (self._filter.innovation / np.sqrt(self._filter.innovation_variance)).reshape(self._num_points, 2)
        seen = np.all(np.isfinite(normalized), axis=1)                   # a missing measurement holds everything
        normalized = np.where(seen[:, np.newaxis], normalized, 0.0)

        keep: float = math.exp(-dt / NIS_TIME)
        self._nis = np.where(seen, keep * self._nis + (1.0 - keep) * np.mean(np.square(normalized), axis=1), self._nis)
        weight: float = 1.0 - math.exp(-dt / BIAS_TIME)
        self._bias = np.where(seen[:, np.newaxis], self._bias + weight * (normalized - self._bias), self._bias)

        if self.adaptation == Adaptation.NIS:
            u = (self._nis - NIS_LOW) / (NIS_HIGH - NIS_LOW)
        elif self.adaptation == Adaptation.BIAS:
            deviation: float = math.sqrt(weight / (2.0 - weight))        # of the low-passed value, for white innovations
            u = (np.max(np.abs(self._bias), axis=1) / deviation - BIAS_LOW) / (BIAS_HIGH - BIAS_LOW)
        else:
            return
        log_level = np.log(self._level)
        target = math.log(low) + np.clip(u, 0.0, 1.0) * (math.log(high) - math.log(low))
        time = np.where(target > log_level, RISE_TIME, FALL_TIME)
        moved = log_level + (target - log_level) * (1.0 - np.exp(-dt / time))
        self._level = np.exp(np.where(seen, moved, log_level))

    def reset(self) -> None:
        """Forget every state and the box's size."""
        self._filter.reset()
        self._size = None
        self._timestamp = None
        self._level = np.full(self._num_points, self.rest_level)
        self._nis = np.ones(self._num_points)
        self._bias = np.zeros((self._num_points, 2))
        self._presence = np.zeros(self._num_points)

    @property
    def presence(self) -> np.ndarray:
        """Each point's low-passed score (n,), 0 to 1; 0.0 where a point has no state."""
        return np.where(self._has_state(), self._presence, 0.0)

    @property
    def certainty(self) -> np.ndarray:
        """How sharp each point's position is (n,): 1.0 with no deviation, 0.0 from ``max_deviation`` on and
        where a point has no state."""
        if self._size is None or self.max_deviation <= 0.0:
            return np.zeros(self._num_points)
        with np.errstate(invalid='ignore'):
            variance = self._filter.position_variance.reshape(self._num_points, 2)
            deviation = np.max(np.sqrt(variance) / self._size, axis=1)
            certainty = 1.0 - np.square(deviation / self.max_deviation)
        return np.where(np.isfinite(certainty), np.clip(certainty, 0.0, 1.0), 0.0)

    @property
    def score(self) -> np.ndarray:
        """Each point's score (n,): its presence times its certainty."""
        return self.presence * self.certainty

    @property
    def level(self) -> np.ndarray:
        """Each point's expected acceleration (n,), box sizes per second squared (a copy)."""
        return self._level.copy()

    @property
    def innovation_nis(self) -> float:
        """The last update's normalized innovation squared per degree of freedom, the mean over the points it
        measured; NaN when it measured none. 1.0 is expected when ``jitter`` fits a still player."""
        with np.errstate(invalid='ignore', divide='ignore'):
            nis = np.square(self._filter.innovation) / self._filter.innovation_variance
        return float(np.mean(nis[np.isfinite(nis)])) if np.any(np.isfinite(nis)) else math.nan

    @property
    def position(self) -> np.ndarray:
        """The estimated positions (n, 2), image coordinates; NaN where a point has no state."""
        return self._filter.position.reshape(self._num_points, 2)

    @property
    def velocity(self) -> np.ndarray:
        """The estimated velocities (n, 2), image sizes per second; NaN where a point has no state."""
        return self._filter.velocity.reshape(self._num_points, 2)

    @property
    def gain(self) -> np.ndarray:
        """The last update's position gains (n, 2); NaN where a point had no measurement or no state."""
        return self._filter.gain.reshape(self._num_points, 2)

    @property
    def size(self) -> np.ndarray | None:
        """The low-passed box size [width, height]; None before the first box."""
        return None if self._size is None else self._size.copy()
