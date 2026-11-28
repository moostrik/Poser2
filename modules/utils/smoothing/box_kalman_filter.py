"""BoxKalmanFilter, a constant-velocity Kalman filter on a box, its noise counted in the box's size (UTILS.md)."""

import math

import numpy as np

START_SPEED_TIME: float = 0.5       # s; a new box's speed is unknown up to the level times this
_MIN_SIZE: float = 1e-12            # a box without a size still has a noise to divide by


class BoxKalmanFilter:
    """One box over time, as its center, width and height, each with a speed; a box is x0, y0, x1, y1. `update`
    takes a measured box at its capture time; `predict` gives the box at any time t, from the state at the last
    update, without changing it.

    Each of the four values has its own filter, state [position, velocity], with a white-noise acceleration:

        step over dt:   p += v * dt;  P = F P F' + Q,  Q = var_a * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]
        update with z:  y = z - p;  S = P00 + r;  K = [P00, P01] / S;  [p, v] += K * y;  P = (I - K H) P

    The noise is counted in the box's size `s`, the estimated width for the center's x and the width, the
    estimated height for the center's y and the height:

        measurement variance   r     = (jitter * s)^2
        acceleration           var_a = (level * s)^2

    with `jitter` the wobble of a still box as a fraction of its size and `level` the expected acceleration in
    box sizes per second squared. Both are read at each update."""

    def __init__(self, box: np.ndarray, t: float, jitter: float, level: float) -> None:
        self.jitter: float = jitter             # fraction of the box's size
        self.level: float = level               # box sizes per second squared
        self.time: float = t                    # the capture time of the last update
        self._p: np.ndarray = to_state(box)     # center x, center y, width, height
        self._v: np.ndarray = np.zeros(4)       # their speeds, per second
        s: np.ndarray = self._sizes()
        self._p00: np.ndarray = np.square(jitter * s)
        self._p01: np.ndarray = np.zeros(4)
        self._p11: np.ndarray = np.square(level * START_SPEED_TIME * s)     # the speeds start unknown
        self._gain: np.ndarray = np.full(4, np.nan)
        self._nis: float = math.nan

    def predict(self, t: float) -> np.ndarray:
        """The box at time `t` (s), the state left as it is; a width or height never below 0."""
        dt: float = max(t - self.time, 0.0)
        return to_box(self._p + self._v * dt)

    def update(self, box: np.ndarray, t: float) -> None:
        """The state stepped to `t` and corrected by `box`, measured at `t`; a `t` before the last update steps 0."""
        dt: float = max(t - self.time, 0.0)
        s: np.ndarray = self._sizes()
        var_a: np.ndarray = np.square(self.level * s)
        r: np.ndarray = np.square(self.jitter * s)
        dt2: float = dt * dt
        p: np.ndarray = self._p + self._v * dt
        p00: np.ndarray = self._p00 + 2.0 * dt * self._p01 + dt2 * self._p11 + var_a * (dt2 * dt2 / 4.0)
        p01: np.ndarray = self._p01 + dt * self._p11 + var_a * (dt2 * dt / 2.0)
        p11: np.ndarray = self._p11 + var_a * dt2

        y: np.ndarray = to_state(box) - p
        S: np.ndarray = np.maximum(p00 + r, _MIN_SIZE ** 2)
        k0: np.ndarray = p00 / S
        k1: np.ndarray = p01 / S
        self._p = p + k0 * y
        self._v = self._v + k1 * y
        self._p00 = (1.0 - k0) * p00
        self._p01 = (1.0 - k0) * p01
        self._p11 = p11 - k1 * p01
        self._gain = k0
        self._nis = float(np.mean(np.square(y) / S))
        self.time = max(t, self.time)

    @property
    def gain(self) -> np.ndarray:
        """The last update's position gains, 0 to 1, for the center's x and y, the width and the height; NaN
        before the first update."""
        return self._gain.copy()

    @property
    def nis(self) -> float:
        """The last update's normalized innovation squared, the mean over the four values; NaN before the first
        update. 1.0 is expected when `jitter` fits a still box."""
        return self._nis

    def _sizes(self) -> np.ndarray:
        """The estimated size each value's noise is counted in: width, height, width, height."""
        width: float = max(float(self._p[2]), _MIN_SIZE)
        height: float = max(float(self._p[3]), _MIN_SIZE)
        return np.array([width, height, width, height])


def to_state(box: np.ndarray) -> np.ndarray:
    """x0, y0, x1, y1 to center x, center y, width, height."""
    w: float = float(box[2] - box[0])
    h: float = float(box[3] - box[1])
    return np.array([float(box[0]) + w / 2, float(box[1]) + h / 2, w, h])


def to_box(state: np.ndarray) -> np.ndarray:
    """Center x, center y, width, height to x0, y0, x1, y1; a width or height below 0 is 0."""
    w: float = max(float(state[2]), 0.0)
    h: float = max(float(state[3]), 0.0)
    return np.array([state[0] - w / 2, state[1] - h / 2, state[0] + w / 2, state[1] + h / 2])
