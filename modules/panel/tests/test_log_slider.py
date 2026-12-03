"""Tests for the log slider's position <-> value mapping."""

import unittest

from ..controls import log_decimals, log_position, log_value


class TestLogSliderMapping(unittest.TestCase):

    def test_endpoints_map_to_min_and_max(self):
        self.assertEqual(log_value(log_position(0.001)), 0.001)
        self.assertEqual(log_value(log_position(100.0)), 100.0)

    def test_midpoint_is_geometric_mean(self):
        low, high = log_position(0.01), log_position(100.0)
        self.assertEqual(log_value((low + high) / 2), 1.0)

    def test_round_trip_keeps_three_significant_digits(self):
        for value in (0.00123, 0.025, 0.7, 1.5, 12.3, 99.9):
            self.assertEqual(log_value(log_position(value)), value)

    def test_value_is_rounded_to_three_significant_digits(self):
        self.assertEqual(log_value(log_position(0.123456)), 0.123)

    def test_every_decade_takes_equal_slider_travel(self):
        travel = [log_position(v * 10) - log_position(v) for v in (0.001, 0.1, 10.0)]
        for t in travel:
            self.assertAlmostEqual(t, 1.0)

    def test_the_number_shows_three_significant_digits(self):
        for value, decimals in ((0.0025, 5), (0.7, 3), (1.0, 2), (19.0, 1), (150.0, 0), (1500.0, 0)):
            self.assertEqual(log_decimals(value), decimals)


if __name__ == "__main__":
    unittest.main()
