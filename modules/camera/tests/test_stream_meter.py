"""The readout of one stream of several cameras: the worst camera's rate, latency and verdict in the group they share,
gray without meters."""

import unittest

from modules.camera import StreamMeter, StreamSettings, update_readout
from modules.utils import Verdict


def _metered(settings: StreamSettings, fps: float, latency: float) -> StreamMeter:
    """A meter that took items at `fps` for two seconds, each `latency` s after its capture."""
    meter = StreamMeter(settings, 'poses')
    for i in range(int(2 * fps)):
        arrival: float = i / fps
        meter.add(arrival, arrival - latency)
    return meter


class TestUpdateReadout(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = StreamSettings()
        self.settings.initialize()

    def test_the_worst_camera_is_shown(self) -> None:
        meters = [_metered(self.settings, 50.0, 0.020), _metered(self.settings, 25.0, 0.030), _metered(self.settings, 50.0, 0.010)]
        update_readout(meters, 2.0, 50.0)
        self.assertEqual((self.settings.health, self.settings.latency), (Verdict.AMBER, 30.0))
        self.assertLess(self.settings.fps, 30.0)

    def test_one_camera_is_shown_as_it_is(self) -> None:
        update_readout([_metered(self.settings, 50.0, 0.020)], 2.0, 50.0)
        self.assertEqual((self.settings.health, self.settings.latency), (Verdict.GREEN, 20.0))

    def test_without_meters_the_group_keeps_its_gray(self) -> None:
        update_readout([], 2.0, 50.0)
        self.assertEqual((self.settings.health, self.settings.fps), (Verdict.GREY, 0.0))


if __name__ == '__main__':
    unittest.main()
