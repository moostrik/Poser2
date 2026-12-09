"""The timing report's stamps: every sample of one timer, kept from start to stop, written into the report."""

import json
import tempfile
import unittest
from pathlib import Path

from modules.utils import PerformanceTimer, timing


class TestTimerStamps(unittest.TestCase):

    def test_only_the_named_timers_samples_from_start_to_stop_are_kept(self) -> None:
        swap = PerformanceTimer(name="stamps swap ")
        other = PerformanceTimer(name="stamps other")
        stamps = timing.TimerStamps("stamps swap")
        swap.add_time(9.0, report=False, timestamp=1.0)         # before start
        stamps.start()
        try:
            swap.add_time(8.0, report=False, timestamp=2.0)
            other.add_time(7.0, report=False, timestamp=3.0)
            swap.add_time(6.0, report=False, timestamp=4.0)
        finally:
            stamps.stop()
        swap.add_time(5.0, report=False, timestamp=5.0)         # after stop
        self.assertEqual(stamps.report(), {'timer': 'stamps swap', 'timestamp_s': [2.0, 4.0], 'time_ms': [8.0, 6.0]})

    def test_the_report_holds_the_stamps(self) -> None:
        stamps = timing.TimerStamps("stamps report")
        timer = PerformanceTimer(name="stamps report")
        stamps.start()
        try:
            timer.add_time(1.5, report=False, timestamp=10.0)
        finally:
            stamps.stop()
        with tempfile.TemporaryDirectory() as folder:
            path = timing.write_report(Path(folder), 'test', True, 0.0, 1.0, {}, {}, stamps)
            report = json.loads(path.read_text(encoding='utf-8'))
            plain = json.loads(timing.write_report(Path(folder), 'plain', True, 0.0, 1.0, {}, {}).read_text(encoding='utf-8'))
        self.assertEqual(report['stamps'], {'timer': 'stamps report', 'timestamp_s': [10.0], 'time_ms': [1.5]})
        self.assertNotIn('stamps', plain)


if __name__ == "__main__":
    unittest.main()
