"""Tests for Latency: the average of the last seconds' latencies."""

import math
import unittest

from modules.utils import Latency


class TestLatency(unittest.TestCase):
    def test_the_average(self):
        latency = Latency()
        self.assertTrue(math.isnan(latency.get_average(1.0)))         # no item: no value
        for i in range(200):                                        # 2 of 200 late
            now = 100.0 + i / 50.0
            self.assertAlmostEqual(latency.add(now, now - (0.100 if i in (50, 150) else 0.030)), 100.0 if i in (50, 150) else 30.0)
        self.assertAlmostEqual(latency.get_average(now), 30.7)
        self.assertTrue(math.isnan(latency.get_average(now + 10.1)))


if __name__ == '__main__':
    unittest.main()
