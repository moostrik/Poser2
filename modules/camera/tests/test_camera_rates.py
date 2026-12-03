"""A camera's rates into its readings: each stream's rate, the poses' included, and 0 after a reset."""

import unittest

from modules.camera import CameraRates, DepthReadings, RigCameraReadings


class _Readings(DepthReadings, RigCameraReadings):
    """A rig camera's readings and its depth's."""


class TestRates(unittest.TestCase):
    def setUp(self) -> None:
        self.readings = _Readings()
        self.rates = CameraRates(self.readings)

    def test_the_poses_have_a_rate(self) -> None:
        for frame in range(31):
            self.rates.add_poses(10.0 + frame / 30.0)
        self.rates.update(11.0)
        self.assertAlmostEqual(self.readings.poses_fps, 30.0, delta=0.1)

    def test_a_reset_sets_every_rate_to_0(self) -> None:
        for frame in range(31):
            arrival: float = 10.0 + frame / 30.0
            self.rates.add_video(arrival, arrival)
            self.rates.add_depth(arrival, arrival)
            self.rates.add_tracklets(arrival, arrival)
            self.rates.add_poses(arrival)
        self.rates.reset()
        readings = self.readings
        self.assertEqual((readings.video_fps, readings.depth_fps, readings.tracker_fps, readings.poses_fps), (0.0, 0.0, 0.0, 0.0))


if __name__ == '__main__':
    unittest.main()
