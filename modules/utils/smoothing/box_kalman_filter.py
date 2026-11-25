"""BoxKalmanFilter, SORT's constant-velocity Kalman filter on a box, stepped by time (UTILS.md)."""

import numpy as np

# SORT's noise shapes per step: the measurement trusts a box's center more than its area and aspect ratio, and the
# process lets the velocities and the aspect ratio change slowly. `process_noise` and `measurement_noise` scale them.
_R: np.ndarray = np.diag([1.0, 1.0, 10.0, 10.0])
_Q: np.ndarray = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])
_H: np.ndarray = np.eye(4, 7)


class BoxKalmanFilter:
    """One box over time, as center, area and aspect ratio with velocities on the center and the area; a box is
    x0, y0, x1, y1. `update` takes a measured box at its capture time; `predict` gives the box at any time t, from the
    state at the last update, without changing it. The process noise grows with the time stepped: `process_noise` is
    per second, so SORT's figures at 30 fps are `process_noise=30.0`, `measurement_noise=1.0`."""

    def __init__(self, box: np.ndarray, t: float, process_noise: float, measurement_noise: float) -> None:
        self.process_noise: float = process_noise
        self.measurement_noise: float = measurement_noise
        self.time: float = t                    # the capture time of the last update
        self._x: np.ndarray = np.zeros(7)
        self._x[:4] = to_state(box)
        self._P: np.ndarray = np.eye(7) * 10.0
        self._P[4:, 4:] *= 1000.0               # the velocities start unknown

    def predict(self, t: float) -> np.ndarray:
        """The box at time `t` (s), the state left as it is."""
        x, _ = self._step(t)
        return to_box(x[:4])

    def update(self, box: np.ndarray, t: float) -> None:
        """The state stepped to `t` and corrected by `box`, measured at `t`; a `t` before the last update steps 0."""
        x, P = self._step(t)
        z: np.ndarray = to_state(box)
        y: np.ndarray = z - _H @ x
        S: np.ndarray = _H @ P @ _H.T + _R * self.measurement_noise
        K: np.ndarray = P @ _H.T @ np.linalg.inv(S)
        self._x = x + K @ y
        self._P = (np.eye(7) - K @ _H) @ P
        self.time = max(t, self.time)

    def _step(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        dt: float = max(t - self.time, 0.0)
        x: np.ndarray = self._x.copy()
        if x[6] * dt + x[2] <= 0:               # the area would go negative: hold it
            x[6] = 0.0
        F: np.ndarray = np.eye(7)
        F[0, 4] = F[1, 5] = F[2, 6] = dt
        return F @ x, F @ self._P @ F.T + _Q * self.process_noise * dt


def to_state(box: np.ndarray) -> np.ndarray:
    """x0, y0, x1, y1 to center x, center y, area, aspect ratio."""
    w: float = float(box[2] - box[0])
    h: float = float(box[3] - box[1])
    return np.array([box[0] + w / 2, box[1] + h / 2, w * h, w / h if h > 0 else 0.0])


def to_box(state: np.ndarray) -> np.ndarray:
    """Center x, center y, area, aspect ratio to x0, y0, x1, y1."""
    w: float = float(np.sqrt(max(state[2] * state[3], 0.0)))
    h: float = float(state[2] / w) if w > 0 else 0.0
    return np.array([state[0] - w / 2, state[1] - h / 2, state[0] + w / 2, state[1] + h / 2])
