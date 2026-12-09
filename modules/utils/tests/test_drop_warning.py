"""DropWarning: drops added between two warnings are one line with their sum, at most once a second; the tally counts
them when they happen, the last 10 s; the totals since each warning's start, and a timing session's drops."""

import threading
import unittest

from modules.utils import DropWarning, Verdict, Waker, timing


class DropWarningTest(unittest.TestCase):
    def setUp(self) -> None:
        DropWarning.clear()
        self.addCleanup(DropWarning.clear)
        self.now: float = 100.0

    def warning(self, stage: str, reason: str = '') -> DropWarning:
        return DropWarning(stage, reason, clock=lambda: self.now)

    def test_drops_are_warned_of_once_a_second_with_their_sum(self) -> None:
        warning = self.warning('test')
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
        self.assertEqual(warning.total, 5)

    def test_a_second_without_drops_says_nothing(self) -> None:
        warning = self.warning('test')
        with self.assertNoLogs('modules.utils.drop_warning', 'WARNING'):
            warning.warn(100.0)
            warning.add(0)
            warning.warn(102.0)
        self.assertEqual(DropWarning.recent(100.0), 0)

    def test_the_reason_is_in_the_line_alone(self) -> None:
        one, other = self.warning('Crop', 'past max_players'), self.warning('Crop')
        one.add(2)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING') as logs:
            one.warn(100.0)
        self.assertIn('Crop past max_players: 2 dropped', logs.output[0])
        other.add()
        self.assertEqual(DropWarning.recent(100.0), 3)
        self.assertEqual((one.total, other.total), (2, 1))

    def test_the_tally_counts_every_stage_over_10_s(self) -> None:
        one, other = self.warning('one'), self.warning('other')
        one.add(3)
        self.now = 105.0
        other.add(2)
        self.assertEqual(DropWarning.recent(105.0), 5)
        self.assertEqual(DropWarning.recent(110.0), 2)
        self.assertEqual(DropWarning.recent(115.0), 0)

    def test_a_drop_that_is_never_warned_of_counts(self) -> None:
        self.warning('one').add()
        self.assertEqual(DropWarning.recent(100.0), 1)

    def test_old_drops_are_let_go_as_new_ones_come(self) -> None:
        warning = self.warning('one')
        for _ in range(100):
            self.now += 1.0
            warning.add()
        self.assertEqual(len(DropWarning._recent), 10)
        self.assertEqual((DropWarning.recent(self.now), warning.total), (10, 100))

    def test_the_verdict_is_grey_until_10_s_after_the_first_picture(self) -> None:
        self.assertEqual(DropWarning.verdict(100.0), Verdict.GREY)
        DropWarning.set_first_picture(100.0)
        DropWarning.set_first_picture(105.0)            # the first alone counts
        self.warning('one').add()
        self.assertEqual(DropWarning.verdict(109.9), Verdict.GREY)
        self.assertEqual(DropWarning.verdict(110.0), Verdict.GREEN)     # the start's drop is 10 s old

    def test_the_verdict_is_amber_with_a_drop_and_red_with_one_in_every_second(self) -> None:
        DropWarning.set_first_picture(100.0)
        warning = self.warning('one')
        self.now = 120.5
        warning.add(1000)
        self.assertEqual(DropWarning.verdict(121.0), Verdict.AMBER)
        for _ in range(8):
            self.now += 1.0
            warning.add()
        self.assertEqual(DropWarning.verdict(129.0), Verdict.AMBER)     # 9 of the 10 seconds
        self.now += 1.0
        self.warning('other').add()
        self.assertEqual(DropWarning.verdict(130.0), Verdict.RED)
        self.assertEqual(DropWarning.verdict(139.9), Verdict.GREEN)

    def test_the_totals_are_every_warnings_since_its_start(self) -> None:
        one, other, same = self.warning('one'), self.warning('other', 'late'), self.warning('one')
        self.assertEqual(DropWarning.totals(), {'one': 0, 'other late': 0})        # known from its start
        one.add(2)
        self.now = 200.0                                    # long past the tally's window
        same.add()
        other.add(4)
        self.assertEqual(DropWarning.totals(), {'one': 3, 'other late': 4})

    def test_a_timing_session_reports_the_drops_in_it(self) -> None:
        before, during = self.warning('before'), self.warning('during')
        before.add(5)
        threading.Timer(0.05, during.add, (2,)).start()
        session = timing.run_session(0.0, 0.2, Waker())
        assert session is not None
        self.assertEqual(session[1], {'before': 0, 'during': 2})

    def test_the_stages_that_dropped_are_named_with_their_counts(self) -> None:
        self.assertEqual(DropWarning.stages(100.0), '')
        DropWarning.set_first_picture(100.0)
        self.now = 111.0
        one, other = self.warning('one'), self.warning('other', 'late')
        one.add(2)
        other.add()
        one.add()
        self.assertEqual(DropWarning.stages(111.0), 'one: 3 dropped, other late: 1 dropped')
        self.assertEqual(DropWarning.stages(121.0), '')


if __name__ == '__main__':
    unittest.main()
