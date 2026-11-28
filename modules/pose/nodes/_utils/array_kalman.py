"""Constant-velocity Kalman filters over an array of values, vectorized in numpy."""

import numpy as np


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
