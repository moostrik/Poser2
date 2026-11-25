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


if __name__ == '__main__':
    unittest.main()
