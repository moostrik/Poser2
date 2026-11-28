"""Constant-velocity Kalman filters over an array of values, vectorized in numpy."""

import math
from enum import IntEnum

import numpy as np

BOX_SIZE_TIME: float = 0.5          # s; time constant of the low-pass on the box's size, so its jitter stays out
START_SPEED_TIME: float = 0.5       # s; a new point's speed is unknown up to the motion level times this
RISE_TIME: float = 0.05             # s; time constant of the level's rise toward the motion level
FALL_TIME: float = 0.3              # s; time constant of the level's fall toward the rest level
NIS_TIME: float = 0.15              # s; fading memory of the averaged normalized innovation squared
NIS_RISE: float = 2.0               # averaged NIS per degree of freedom (expected 1) above which the level rises
NIS_FALL: float = 0.5               # averaged NIS per degree of freedom below which the level falls
BIAS_TIME: float = 1.0 / (2.0 * math.pi * 1.0)    # s; low-pass on the normalized innovation: a 1 Hz cutoff
BIAS_RISE: float = 2.6              # standard deviations of the low-passed innovation above which the level rises
BIAS_FALL: float = 1.3              # standard deviations of the low-passed innovation below which the level falls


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
    first time, or first after a reset, starts at the measurement with velocity 0. A value with no valid
    measurement for longer than ``reset_gap`` seconds loses its state (NaN) and starts again.
    """

    def __init__(self, size: int, reset_gap: float = 0.25) -> None:
        if size <= 0:
            raise ValueError("size must be positive.")
        self._size: int = size
        self.reset_gap: float = reset_gap                            # s
        self._p: np.ndarray = np.full(size, np.nan)                  # position; NaN = no state
        self._v: np.ndarray = np.zeros(size)                         # velocity (units per second)
        self._p00: np.ndarray = np.zeros(size)
        self._p01: np.ndarray = np.zeros(size)
        self._p11: np.ndarray = np.zeros(size)
        self._gap: np.ndarray = np.zeros(size)                       # s since the last valid measurement
        self._innovation: np.ndarray = np.full(size, np.nan)
        self._innovation_variance: np.ndarray = np.full(size, np.nan)
        self._gain: np.ndarray = np.full(size, np.nan)

    def predict(self, dt: float, sigma_a: float | np.ndarray) -> None:
        """Carry every state ``dt`` seconds on; ``sigma_a`` is the acceleration's standard deviation, one for
        all values or one per value. A value past ``reset_gap`` without a measurement loses its state."""
        if dt <= 0.0:
            return
        var_a = np.square(sigma_a)
        dt2: float = dt * dt
        self._p = self._p + self._v * dt
        self._p00 = self._p00 + 2.0 * dt * self._p01 + dt2 * self._p11 + var_a * (dt2 * dt2 / 4.0)
        self._p01 = self._p01 + dt * self._p11 + var_a * (dt2 * dt / 2.0)
        self._p11 = self._p11 + var_a * dt2
        self._gap = self._gap + dt
        self._clear(np.isfinite(self._p) & (self._gap > self.reset_gap))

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
        self._gap = np.where(valid, 0.0, self._gap)
        self._innovation = np.where(both, y, np.nan)
        self._innovation_variance = np.where(both, s, np.nan)
        self._gain = np.where(both, k0, np.nan)

    def reset(self) -> None:
        """Forget every state."""
        self._clear(np.ones(self._size, dtype=bool))

    def _clear(self, lanes: np.ndarray) -> None:
        self._p = np.where(lanes, np.nan, self._p)
        self._v = np.where(lanes, 0.0, self._v)
        self._p00 = np.where(lanes, 0.0, self._p00)
        self._p01 = np.where(lanes, 0.0, self._p01)
        self._p11 = np.where(lanes, 0.0, self._p11)
        self._gap = np.where(lanes, 0.0, self._gap)

    @property
    def position(self) -> np.ndarray:
        """The estimated positions (a copy); NaN where a value has no state."""
        return self._p.copy()

    @property
    def velocity(self) -> np.ndarray:
        """The estimated velocities, units per second (a copy); NaN where a value has no state."""
        return np.where(np.isfinite(self._p), self._v, np.nan)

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

    The level is kept per point, for its x and y together, between ``rest_level`` and ``motion_level``. It
    moves in the log domain, toward the motion level over ``RISE_TIME`` and toward the rest level over
    ``FALL_TIME``, by the ``adaptation``, on the innovation ``y`` and its variance ``S`` of each update:

        OFF     the rest level always
        NIS     (y_x^2 / S_x + y_y^2 / S_y) / 2, averaged with a fading memory of ``NIS_TIME``: above
                ``NIS_RISE`` the level rises, below ``NIS_FALL`` it falls
        BIAS    y / sqrt(S) per coordinate, low-passed over ``BIAS_TIME``; for white innovations that has the
                standard deviation sqrt(w / (2 - w)), w the weight of a new sample: with the larger of |x| and
                |y| above ``BIAS_RISE`` of those the level rises, below ``BIAS_FALL`` it falls

    Between the two thresholds the level holds, and on a missing measurement the statistic and the level hold.
    """

    def __init__(self, num_points: int, jitter: float = 0.005, rest_level: float = 0.1, motion_level: float = 5.0,
                 reset_gap: float = 0.25, adaptation: Adaptation = Adaptation.OFF) -> None:
        self._num_points: int = num_points
        self.adaptation: Adaptation = adaptation
        self.jitter: float = jitter                                  # fraction of the box
        self.rest_level: float = rest_level                          # box sizes per second squared
        self.motion_level: float = motion_level                      # box sizes per second squared
        self._filter: Kalman = Kalman(num_points * 2, reset_gap)
        self._size: np.ndarray | None = None                         # the low-passed box size [width, height]
        self._timestamp: float | None = None
        self._level: np.ndarray = np.full(num_points, rest_level)    # per point, box sizes per second squared
        self._nis: np.ndarray = np.ones(num_points)                  # the averaged NIS per degree of freedom
        self._bias: np.ndarray = np.zeros((num_points, 2))           # the low-passed normalized innovation

    @property
    def reset_gap(self) -> float:
        return self._filter.reset_gap

    @reset_gap.setter
    def reset_gap(self, value: float) -> None:
        self._filter.reset_gap = value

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
        self._filter.predict(dt, np.repeat(self._level, 2) * s)

        with np.errstate(invalid='ignore', divide='ignore'):
            measured = has_box & np.all(np.isfinite(points), axis=1) & (scores > 0.0)
            z = np.where(measured[:, np.newaxis], points, np.nan).reshape(-1)
            r = np.square(self.jitter * s) / np.repeat(np.where(measured, scores, np.nan), 2)
        self._filter.update(z, r, np.square(self.motion_level * START_SPEED_TIME * s))
        self._adapt(dt, low, high)

    def _adapt(self, dt: float, low: float, high: float) -> None:
        """Both statistics from the update's innovations, and the level moved by the one the adaptation names."""
        stateless = ~np.all(np.isfinite(self._filter.position.reshape(self._num_points, 2)), axis=1)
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
            rise = seen & (self._nis > NIS_RISE)
            fall = seen & (self._nis < NIS_FALL)
        elif self.adaptation == Adaptation.BIAS:
            deviation: float = math.sqrt(weight / (2.0 - weight))        # of the low-passed value, for white innovations
            peak = np.max(np.abs(self._bias), axis=1)
            rise = seen & (peak > BIAS_RISE * deviation)
            fall = seen & (peak < BIAS_FALL * deviation)
        else:
            return
        log_level = np.log(self._level)
        risen = log_level + (math.log(high) - log_level) * (1.0 - math.exp(-dt / RISE_TIME))
        fallen = log_level + (math.log(low) - log_level) * (1.0 - math.exp(-dt / FALL_TIME))
        self._level = np.exp(np.where(rise, risen, np.where(fall, fallen, log_level)))

    def reset(self) -> None:
        """Forget every state and the box's size."""
        self._filter.reset()
        self._size = None
        self._timestamp = None
        self._level = np.full(self._num_points, self.rest_level)
        self._nis = np.ones(self._num_points)
        self._bias = np.zeros((self._num_points, 2))

    @property
    def level(self) -> np.ndarray:
        """Each point's expected acceleration (n,), box sizes per second squared (a copy)."""
        return self._level.copy()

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
