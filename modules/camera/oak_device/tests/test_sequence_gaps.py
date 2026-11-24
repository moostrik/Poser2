"""A device stream's message numbers: a number skipped is a frame dropped on the way, counted once."""

import unittest

from modules.camera.oak_device import SequenceGaps


class SequenceGapsTest(unittest.TestCase):
    def test_numbers_in_order_skip_none(self) -> None:
        gaps = SequenceGaps('test')
        with self.assertLogs('modules.camera.oak_device.sequence_gaps', 'INFO'):
            self.assertEqual(gaps.count(7), 0)
        self.assertEqual([gaps.count(n) for n in (8, 9, 10)], [0, 0, 0])

    def test_a_gap_counts_the_numbers_skipped(self) -> None:
        gaps = SequenceGaps('test')
        with self.assertLogs('modules.camera.oak_device.sequence_gaps', 'INFO'):
            gaps.count(0)
        self.assertEqual(gaps.count(1), 0)
        self.assertEqual(gaps.count(4), 2)
        self.assertEqual(gaps.count(5), 0)

    def test_without_a_first_number_the_count_starts_at_the_first_that_comes(self) -> None:
        with self.assertLogs('modules.camera.oak_device.sequence_gaps', 'INFO') as logs:
            self.assertEqual(SequenceGaps('test').count(120), 0)
        self.assertIn('first message is number 120', logs.output[0])

    def test_with_a_first_number_the_numbers_before_the_first_that_comes_count(self) -> None:
        gaps = SequenceGaps('test', first=0)
        with self.assertLogs('modules.camera.oak_device.sequence_gaps', 'INFO'):
            self.assertEqual(gaps.count(3), 3)
        self.assertEqual(gaps.count(4), 0)

    def test_a_number_that_comes_back_late_counts_nothing(self) -> None:
        gaps = SequenceGaps('test')
        with self.assertLogs('modules.camera.oak_device.sequence_gaps', 'INFO'):
            gaps.count(5)
        self.assertEqual(gaps.count(3), 0)


if __name__ == '__main__':
    unittest.main()
