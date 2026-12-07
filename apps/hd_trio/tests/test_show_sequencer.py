"""The show: the panel's start, stop and skip on the playlist, the read-only fields, and the end callback."""

import threading
import unittest

from modules.sequencer import SequencerState

from ..settings import ShowSequencerSettings, ShowState
from ..show_sequencer import ShowSequencer


def settings(states: list[ShowState], durations: dict[ShowState, float]) -> ShowSequencerSettings:
    s = ShowSequencerSettings()
    s.states = states
    s.durations = [durations.get(state, 0.0) for state in ShowState]
    s.initialize()
    return s


class ShowSequencerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings([ShowState.WELCOME_IN, ShowState.WELCOME, ShowState.OUTRO],
                                 {ShowState.WELCOME_IN: 1.0, ShowState.WELCOME: 1.0, ShowState.OUTRO: 1.0})
        self.sequencer = ShowSequencer(self.settings)
        self.states: list[SequencerState] = []
        self.sequencer.add_state_callback(self.states.append)
        self.ends: list[None] = []
        self.sequencer.add_end_callback(lambda: self.ends.append(None))

    def tearDown(self) -> None:
        self.sequencer.stop()

    def test_it_rests_done_on_outro(self) -> None:
        self.sequencer.update(0.0)
        self.assertEqual(self.settings.state, ShowState.OUTRO)
        self.assertTrue(self.states[-1].done)
        self.assertEqual(self.settings.progress, 1.0)
        self.assertEqual(self.ends, [])                                   # no end at boot

    def test_a_start_from_another_thread_begins_at_the_next_tick(self) -> None:
        self.sequencer.update(0.0)
        thread = threading.Thread(target=ShowSequencerSettings.start.fire, args=(self.settings,))
        thread.start()
        thread.join()
        self.assertEqual(self.settings.state, ShowState.OUTRO)
        self.sequencer.update(10.0)
        self.assertEqual(self.settings.state, ShowState.WELCOME_IN)
        self.sequencer.update(10.5)
        self.assertAlmostEqual(self.settings.state_progress, 0.5)        # timed from the tick it started on
        self.assertAlmostEqual(self.settings.progress, 0.5 / 3.0)

    def test_skip_goes_to_the_next_state(self) -> None:
        self.sequencer.update(0.0)
        ShowSequencerSettings.start.fire(self.settings)
        self.sequencer.update(0.1)
        ShowSequencerSettings.skip.fire(self.settings)
        self.sequencer.update(0.2)
        self.assertEqual(self.settings.state, ShowState.WELCOME)

    def test_the_end_of_outro_ends_the_show_and_calls_the_end_callback(self) -> None:
        self.sequencer.update(0.0)
        ShowSequencerSettings.start.fire(self.settings)
        for tick in range(1, 40):
            self.sequencer.update(0.1 * tick)
        self.assertTrue(self.states[-1].done)
        self.assertEqual(self.settings.state, ShowState.OUTRO)
        self.assertEqual(len(self.ends), 1)

    def test_stop_ends_the_show_on_outro(self) -> None:
        self.sequencer.update(0.0)
        ShowSequencerSettings.start.fire(self.settings)
        self.sequencer.update(0.1)
        ShowSequencerSettings.stop.fire(self.settings)
        self.sequencer.update(0.2)
        self.assertEqual(self.settings.state, ShowState.OUTRO)
        self.assertTrue(self.states[-1].done)
        self.assertEqual(self.settings.progress, 1.0)
        self.assertEqual(len(self.ends), 1)

    def test_stop_unbinds_the_settings(self) -> None:
        self.sequencer.stop()
        self.sequencer.update(0.0)
        ShowSequencerSettings.start.fire(self.settings)
        self.sequencer.update(0.1)
        self.assertEqual(self.settings.state, ShowState.OUTRO)


if __name__ == '__main__':
    unittest.main()
