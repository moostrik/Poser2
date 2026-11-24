"""ChunkTimer: start runs it, it fires split every split_seconds, stop ends it and unbinds."""

import time
import unittest

from modules.recording import ChunkTimer, ChunkTimerSettings


class ChunkTimerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = ChunkTimerSettings(split_seconds=1)
        self.splits: list[bool] = []
        self.settings.bind(ChunkTimerSettings.split, self.splits.append)
        self.timer = ChunkTimer(self.settings)

    def tearDown(self) -> None:
        self.timer.stop()

    def test_start_runs_the_timer_and_it_splits(self) -> None:
        ChunkTimerSettings.start.fire(self.settings)
        self.assertTrue(self.settings.running)
        time.sleep(1.2)
        self.assertEqual(len(self.splits), 1)

    def test_stop_ends_the_timer(self) -> None:
        ChunkTimerSettings.start.fire(self.settings)
        ChunkTimerSettings.stop.fire(self.settings)
        self.assertFalse(self.settings.running)
        time.sleep(1.2)
        self.assertEqual(self.splits, [])

    def test_teardown_unbinds_start(self) -> None:
        self.timer.stop()
        ChunkTimerSettings.start.fire(self.settings)
        self.assertFalse(self.settings.running)


if __name__ == '__main__':
    unittest.main()
