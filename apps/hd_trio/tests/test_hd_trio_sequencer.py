"""The sequencer: its start and end, the panel's skip on the playlist, the read-only fields, and the end callback."""

import threading
import unittest

from modules.sequencer import SequencerState

from ..settings import HdTrioSequencerSettings, HdTrioState
from ..hd_trio_sequencer import HdTrioSequencer


def settings(states: list[HdTrioState], durations: dict[HdTrioState, float]) -> HdTrioSequencerSettings:
    s = HdTrioSequencerSettings()
    s.states = states
    s.durations = [durations.get(state, 0.0) for state in HdTrioState]
    s.initialize()
    return s


class HdTrioSequencerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = settings([HdTrioState.WELCOME_IN, HdTrioState.WELCOME, HdTrioState.OUTRO],
                                 {HdTrioState.WELCOME_IN: 1.0, HdTrioState.WELCOME: 1.0, HdTrioState.OUTRO: 1.0})
        self.sequencer = HdTrioSequencer(self.settings)
        self.states: list[SequencerState] = []
        self.sequencer.add_state_callback(self.states.append)
        self.ends: list[None] = []
        self.sequencer.add_end_callback(lambda: self.ends.append(None))

    def tearDown(self) -> None:
        self.sequencer.stop()

    def test_it_rests_done_on_outro(self) -> None:
        self.sequencer.update(0.0)
        self.assertEqual(self.settings.state, HdTrioState.OUTRO)
        self.assertTrue(self.states[-1].done)
        self.assertEqual(self.settings.progress, 1.0)
        self.assertEqual(self.ends, [])                                   # no end at boot

    def test_a_start_from_another_thread_begins_at_the_next_tick(self) -> None:
        self.sequencer.update(0.0)
        thread = threading.Thread(target=self.sequencer.start_show)
        thread.start()
        thread.join()
        self.assertEqual(self.settings.state, HdTrioState.OUTRO)
        self.sequencer.update(10.0)
        self.assertEqual(self.settings.state, HdTrioState.WELCOME_IN)
        self.sequencer.update(10.5)
        self.assertAlmostEqual(self.settings.state_progress, 0.5)        # timed from the tick it started on
        self.assertAlmostEqual(self.settings.progress, 0.5 / 3.0)

    def test_skip_goes_to_the_next_state(self) -> None:
        self.sequencer.update(0.0)
        self.sequencer.start_show()
        self.sequencer.update(0.1)
        HdTrioSequencerSettings.skip.fire(self.settings)
        self.sequencer.update(0.2)
        self.assertEqual(self.settings.state, HdTrioState.WELCOME)

    def test_the_end_of_outro_ends_the_sequencer_and_calls_the_end_callback(self) -> None:
        self.sequencer.update(0.0)
        self.sequencer.start_show()
        for tick in range(1, 40):
            self.sequencer.update(0.1 * tick)
        self.assertTrue(self.states[-1].done)
        self.assertEqual(self.settings.state, HdTrioState.OUTRO)
        self.assertEqual(len(self.ends), 1)

    def test_stop_ends_the_sequencer_on_outro(self) -> None:
        self.sequencer.update(0.0)
        self.sequencer.start_show()
        self.sequencer.update(0.1)
        self.sequencer.end_show()
        self.sequencer.update(0.2)
        self.assertEqual(self.settings.state, HdTrioState.OUTRO)
        self.assertTrue(self.states[-1].done)
        self.assertEqual(self.settings.progress, 1.0)
        self.assertEqual(len(self.ends), 1)

    def test_stop_unbinds_the_settings(self) -> None:
        self.sequencer.update(0.0)
        self.sequencer.start_show()
        self.sequencer.update(0.1)
        self.sequencer.stop()
        HdTrioSequencerSettings.skip.fire(self.settings)
        self.sequencer.update(0.2)
        self.assertEqual(self.settings.state, HdTrioState.WELCOME_IN)


if __name__ == '__main__':
    unittest.main()
