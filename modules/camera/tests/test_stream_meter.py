"""The readout of one stream of several cameras: the worst camera's rate, latency and verdict in the group they share,
gray without meters; a meter's latency and interval timers."""

import unittest

from modules.camera import StreamMeter, StreamSettings, update_readout
from modules.utils import PerformanceTimer, Verdict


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


class TestTimers(unittest.TestCase):
    """A meter's latencies and the intervals between its items' stamps, as the timing session reports them."""

    def setUp(self) -> None:
        self.settings = StreamSettings()
        self.settings.initialize()

    def test_the_latency_and_the_interval_of_the_stamps(self) -> None:
        meter = StreamMeter(self.settings, 'timed')
        PerformanceTimer.start_session()
        for arrival, stamp in ((1.030, 1.000), (1.055, 1.020), (1.100, 1.060)):
            meter.add(arrival, stamp)
        stats = PerformanceTimer.stop_session()
        self.assertEqual(stats['timed latency']['count'], 3)
        self.assertAlmostEqual(stats['timed latency']['mean'], 35.0)
        self.assertEqual(stats['timed interval']['count'], 2)
        self.assertAlmostEqual(stats['timed interval']['mean'], 30.0)

    def test_a_stream_without_stamps_is_timed_by_its_arrivals(self) -> None:
        meter = StreamMeter(self.settings, 'arrivals')
        PerformanceTimer.start_session()
        for arrival in (1.000, 1.020, 1.050):
            meter.add(arrival)
        meter.reset()
        meter.add(5.000)                    # after a reset, a first item again
        stats = PerformanceTimer.stop_session()
        self.assertNotIn('arrivals latency', stats)
        self.assertEqual(stats['arrivals interval']['count'], 2)
        self.assertAlmostEqual(stats['arrivals interval']['max'], 30.0)


if __name__ == '__main__':
    unittest.main()
