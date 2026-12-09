"""Tests for Latency: the average of the last seconds' latencies, and each latency a sample of its timer."""

import math
import unittest

from modules.utils import Latency, PerformanceTimer


class TestLatency(unittest.TestCase):
    def test_each_latency_is_a_sample_of_its_timer(self):
        latency = Latency('latency test')
        PerformanceTimer.start_session()
        latency.add(1.010, 1.000)
        latency.add(1.050, 1.020)
        stats = PerformanceTimer.stop_session()
        self.assertEqual(stats['latency test']['count'], 2)
        self.assertAlmostEqual(stats['latency test']['mean'], 20.0)

    def test_the_average(self):
        latency = Latency('average test')
        self.assertTrue(math.isnan(latency.get_average(1.0)))         # no item: no value
        for i in range(200):                                        # 2 of 200 late
            now = 100.0 + i / 50.0
            self.assertAlmostEqual(latency.add(now, now - (0.100 if i in (50, 150) else 0.030)), 100.0 if i in (50, 150) else 30.0)
        self.assertAlmostEqual(latency.get_average(now), 30.7)
        self.assertTrue(math.isnan(latency.get_average(now + 10.1)))


if __name__ == '__main__':
    unittest.main()
