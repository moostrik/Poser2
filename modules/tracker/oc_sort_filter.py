"""OcSortFilter: OC-SORT's Kalman filter of one track's box, with the re-update (ORU) after a loss. Adapted from
noahcao/OC_SORT (`ocsort.py`, `kalmanfilter.py`); the notices are in `LICENSE_OC_SORT`."""

import numpy as np

# State: center x, center y, area, aspect ratio (width / height), and the speeds of the first three, a run
_F: np.ndarray = np.eye(7)
_F[0, 4] = _F[1, 5] = _F[2, 6] = 1.0
_H: np.ndarray = np.eye(4, 7)
_Q: np.ndarray = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])       # the process noise, in the state's units
_R: np.ndarray = np.diag([1.0, 1.0, 10.0, 10.0])                         # the measurement's
_P: np.ndarray = np.diag([10.0, 10.0, 10.0, 10.0, 10000.0, 10000.0, 10000.0])


class OcSortFilter:
    """A box as x0, y0, x1, y1 in pixels of the tracker's frame, stepped one detector run at a time: `predict` once a
    run, then `update` with the run's box or `miss` without one."""

    def __init__(self, box: np.ndarray) -> None:
        self._x: np.ndarray = np.zeros(7)
        self._x[:4] = _to_measurement(box)
        self._p: np.ndarray = _P.copy()
        self._last: np.ndarray = self._x[:4].copy()                     # the last box it was updated with, as a measurement
        self._frozen: tuple[np.ndarray, np.ndarray] | None = None       # the state predicted to the first run missed
        self._missed: int = 0

    def predict(self) -> np.ndarray:
        """The state a run further; the box it gives."""
        if self._x[6] + self._x[2] <= 0:            # an area never shrinks below 0
            self._x[6] = 0.0
        self._step()
        return _to_box(self._x)

    def miss(self) -> None:
        """A run without a box."""
        if self._frozen is None:
            self._frozen = self._x.copy(), self._p.copy()
        self._missed += 1

    def update(self, box: np.ndarray) -> None:
        """A run's box; after a loss the state first goes the straight way from the last box to it (`_re_update`)."""
        measured: np.ndarray = _to_measurement(box)
        if self._frozen is not None:
            self._re_update(measured)
        self._correct(measured)
        self._last = measured

    def _re_update(self, measured: np.ndarray) -> None:
        assert self._frozen is not None
        self._x, self._p = self._frozen
        gap: int = self._missed + 1
        first, last = _to_line(self._last), _to_line(measured)
        for run in range(1, gap + 1):
            center_x, center_y, width, height = first + (last - first) * (run / gap)
            self._correct(np.array([center_x, center_y, width * height, width / height]))
            if run < gap:
                self._step()
        self._frozen = None
        self._missed = 0

    def _step(self) -> None:
        self._x = _F @ self._x
        self._p = _F @ self._p @ _F.T + _Q

    def _correct(self, measured: np.ndarray) -> None:
        gain: np.ndarray = self._p @ _H.T @ np.linalg.inv(_H @ self._p @ _H.T + _R)
        self._x = self._x + gain @ (measured - _H @ self._x)
        rest: np.ndarray = np.eye(7) - gain @ _H
        self._p = rest @ self._p @ rest.T + gain @ _R @ gain.T


def _to_measurement(box: np.ndarray) -> np.ndarray:
    """x0, y0, x1, y1 to center x, center y, area, aspect ratio."""
    width, height = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + width / 2, box[1] + height / 2, width * height, width / (height + 1e-6)])


def _to_line(measured: np.ndarray) -> np.ndarray:
    """A measurement as center x, center y, width, height, which the straight way is linear in."""
    center_x, center_y, area, ratio = measured
    return np.array([center_x, center_y, np.sqrt(area * ratio), np.sqrt(area / ratio)])


def _to_box(state: np.ndarray) -> np.ndarray:
    """A state to x0, y0, x1, y1; without a size where its area or ratio is below 0."""
    width: float = float(np.sqrt(max(state[2] * state[3], 0.0)))
    height: float = float(state[2] / width) if width > 0 else 0.0
    return np.array([state[0] - width / 2, state[1] - height / 2, state[0] + width / 2, state[1] + height / 2])
