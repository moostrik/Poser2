"""Tests for Latency: the average and the 99th percentile of the last seconds' latencies."""

import unittest

from modules.utils import Latency


class TestLatency(unittest.TestCase):
    def test_the_average_and_the_99th_percentile(self):
        latency = Latency()
        self.assertEqual((latency.get_average(1.0), latency.get_percentile_99(1.0)), (0.0, 0.0))
        for i in range(200):                                        # 2 of 200 late: 1%
            now = 100.0 + i / 50.0
            self.assertAlmostEqual(latency.add(now, now - (0.100 if i in (50, 150) else 0.030)), 100.0 if i in (50, 150) else 30.0)
        self.assertAlmostEqual(latency.get_average(now), 30.7)
        self.assertAlmostEqual(latency.get_percentile_99(now), 30.0)
        latency.add(now, now - 0.100)                               # a third
        self.assertAlmostEqual(latency.get_percentile_99(now), 100.0)
        self.assertEqual(latency.get_average(now + 10.1), 0.0)


if __name__ == '__main__':
    unittest.main()
