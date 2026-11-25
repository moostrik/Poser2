"""BoxKalmanFilter: a box moving at constant speed, measured at its capture times, is predicted to a later time; half
or twice the time step gives half or twice the motion; a prediction leaves the state as it was."""

import unittest

import numpy as np

from modules.utils import BoxKalmanFilter


def box(x: float) -> np.ndarray:
    return np.array([x, 200.0, x + 100.0, 500.0])


class BoxKalmanFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.speed: float = 300.0       # pixels a second, in x
        self.filter = BoxKalmanFilter(box(100.0), 0.0, process_noise=30.0, measurement_noise=1.0)
        for frame in range(1, 61):      # two seconds at 30 fps, measured at their capture times
            t: float = frame / 30.0
            self.filter.update(box(100.0 + self.speed * t), t)

    def test_a_box_at_constant_speed_is_predicted_to_a_later_time(self) -> None:
        t: float = 2.0 + 0.05
        np.testing.assert_allclose(self.filter.predict(t), box(100.0 + self.speed * t), atol=2.0)

    def test_half_or_twice_the_time_step_gives_half_or_twice_the_motion(self) -> None:
        now: float = self.filter.time
        x_now: float = self.filter.predict(now)[0]
        step: float = 1.0 / 30.0
        moved: float = self.filter.predict(now + step)[0] - x_now
        self.assertAlmostEqual(self.filter.predict(now + step / 2)[0] - x_now, moved / 2, places=6)
        self.assertAlmostEqual(self.filter.predict(now + step * 2)[0] - x_now, moved * 2, places=6)
        self.assertAlmostEqual(moved, self.speed * step, delta=0.5)

    def test_a_prediction_leaves_the_state(self) -> None:
        first: np.ndarray = self.filter.predict(3.0)
        self.filter.predict(10.0)
        np.testing.assert_allclose(self.filter.predict(3.0), first)

    def test_the_aspect_ratio_is_kept(self) -> None:
        x0, y0, x1, y1 = self.filter.predict(2.5)
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 100.0 / 300.0, places=2)


if __name__ == '__main__':
    unittest.main()
