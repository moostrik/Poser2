"""DropWarning: drops added between two warnings are one line with their sum, at most once a second."""

import unittest

from modules.utils import DropWarning


class DropWarningTest(unittest.TestCase):
    def test_drops_are_warned_of_once_a_second_with_their_sum(self) -> None:
        warning = DropWarning('test')
        warning.add(3)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING') as logs:
            warning.warn(100.0)
        self.assertIn('test: 3 dropped', logs.output[0])
        warning.add()
        warning.add()
        with self.assertNoLogs('modules.utils.drop_warning', 'WARNING'):
            warning.warn(100.5)                         # within the second: kept for the next
        with self.assertLogs('modules.utils.drop_warning', 'WARNING') as logs:
            warning.warn(101.1)
        self.assertIn('test: 2 dropped', logs.output[0])

    def test_a_second_without_drops_says_nothing(self) -> None:
        warning = DropWarning('test')
        with self.assertNoLogs('modules.utils.drop_warning', 'WARNING'):
            warning.warn(100.0)
            warning.add(0)
            warning.warn(102.0)

    def test_the_tally_counts_every_warning_and_forgets_after_10_s(self) -> None:
        now = 1e6                                           # after every other test's
        DropWarning.recent(now)
        one, other = DropWarning('one'), DropWarning('other')
        one.add(3)
        other.add(2)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING'):
            one.warn(now)
            other.warn(now + 5.0)
        self.assertEqual(DropWarning.recent(now + 5.0), 5)
        self.assertEqual(DropWarning.recent(now + 10.0), 2)
        self.assertEqual(DropWarning.recent(now + 15.0), 0)


if __name__ == '__main__':
    unittest.main()
