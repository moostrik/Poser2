"""Sequencer: the triggers, the tick order, the requests, pause and FINAL."""

import threading
import unittest
from typing import Any

from modules.sequencer import FINAL, Sequencer, SequencerState, State, after, on, when


class Recording(State[Any]):
    """A state that writes what happens to it into a shared log."""

    def __init__(self, id: int, log: list[str], transitions=()) -> None:
        super().__init__(id, transitions)
        self.log = log

    def enter(self, inputs: Any = None) -> None:
        self.log.append(f'enter {self.id}')

    def update(self, inputs: Any = None) -> None:
        self.log.append(f'update {self.id}')

    def exit(self, inputs: Any = None) -> None:
        self.log.append(f'exit {self.id}')


class SequencerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.log: list[str] = []
        self.states: list[SequencerState] = []

    def machine(self, transitions: dict[int, list], shared=()) -> Sequencer:
        sequencer = Sequencer([Recording(id, self.log, t) for id, t in transitions.items()], initial=0, shared=shared)
        sequencer.add_state_callback(self.states.append)
        return sequencer

    def test_after_fires_at_its_time_read_when_used(self) -> None:
        seconds = [1.0]
        sequencer = self.machine({0: [after(lambda: seconds[0], 1)], 1: []})
        sequencer.update(0.0, None)
        seconds[0] = 2.0
        sequencer.update(1.5, None)
        self.assertEqual(sequencer.state, 0)
        sequencer.update(2.0, None)
        self.assertEqual(sequencer.state, 1)

    def test_the_first_transition_that_fires_wins(self) -> None:
        sequencer = self.machine({0: [when(lambda i: i['a'], 1), when(lambda i: i['b'], 2)], 1: [], 2: []})
        sequencer.update(0.0, {'a': False, 'b': False})
        sequencer.update(0.1, {'a': True, 'b': True})
        self.assertEqual(sequencer.state, 1)

    def test_a_switch_runs_the_new_states_update_in_the_same_tick(self) -> None:
        sequencer = self.machine({0: [after(0.5, 1)], 1: []})
        sequencer.update(0.0, None)
        self.log.clear()
        sequencer.update(1.0, None)
        self.assertEqual(self.log, ['update 0', 'exit 0', 'enter 1', 'update 1'])
        self.assertEqual(self.states[-1].state, 1)

    def test_an_event_is_used_once_and_dropped_when_no_transition_takes_it(self) -> None:
        sequencer = self.machine({0: [on('go', 1)], 1: [on('go', 0)]})
        sequencer.update(0.0, None)
        sequencer.submit_event('go')
        sequencer.submit_event('nothing')
        sequencer.update(0.1, None)
        self.assertEqual(sequencer.state, 1)
        sequencer.update(0.2, None)
        self.assertEqual(sequencer.state, 1)

    def test_while_paused_an_event_only_the_state_takes_is_dropped(self) -> None:
        sequencer = self.machine({0: [on('go', 1)], 1: []})
        sequencer.update(0.0, None)
        sequencer.set_pause(True)
        sequencer.submit_event('go')
        sequencer.update(0.1, None)
        self.assertEqual(sequencer.state, 0)
        sequencer.set_pause(False)
        sequencer.update(0.2, None)
        self.assertEqual(sequencer.state, 0)                      # used once: gone, not kept for later

    def test_once_done_an_event_is_dropped(self) -> None:
        sequencer = self.machine({0: [after(1.0, FINAL), on('go', 1)], 1: []}, shared=[on('go', 1)])
        sequencer.update(0.0, None)
        sequencer.update(1.0, None)
        sequencer.submit_event('go')
        sequencer.update(1.1, None)
        self.assertTrue(sequencer.done)
        self.assertEqual(sequencer.state, 0)

    def test_requests_from_another_thread_are_taken_at_the_next_tick(self) -> None:
        sequencer = self.machine({0: [], 1: []})
        sequencer.update(0.0, None)
        thread = threading.Thread(target=sequencer.goto, args=(1,))
        thread.start()
        thread.join()
        self.assertEqual(sequencer.state, 0)
        sequencer.update(0.1, None)
        self.assertEqual(sequencer.state, 1)
        self.assertEqual(self.states[-1].elapsed, 0.0)

    def test_the_shared_transitions_act_from_any_state(self) -> None:
        sequencer = self.machine({0: [after(1.0, 1)], 1: [], 2: []}, shared=[when(lambda i: i, 2)])
        sequencer.update(0.0, False)
        sequencer.update(0.5, True)
        self.assertEqual(sequencer.state, 2)

    def test_pause_stops_time_and_the_states_transitions(self) -> None:
        sequencer = self.machine({0: [after(1.0, 1), when(lambda i: i, 1)], 1: []})
        sequencer.update(0.0, False)
        sequencer.set_pause(True)
        sequencer.update(0.5, True)
        sequencer.update(5.0, True)
        self.assertEqual(sequencer.state, 0)
        self.assertIn('update 0', self.log[-1])
        sequencer.set_pause(False)
        sequencer.update(5.2, False)
        self.assertAlmostEqual(self.states[-1].elapsed, 0.5)     # paused from the tick at 0.5 to the one at 5.2
        self.assertEqual(sequencer.state, 0)

    def test_goto_acts_while_paused(self) -> None:
        sequencer = self.machine({0: [], 1: []})
        sequencer.update(0.0, None)
        sequencer.set_pause(True)
        sequencer.goto(1)
        sequencer.update(0.1, None)
        self.assertEqual(sequencer.state, 1)

    def test_final_ends_the_machine_on_its_state_at_progress_one(self) -> None:
        sequencer = self.machine({0: [after(1.0, FINAL)]})
        sequencer.update(0.0, None)
        sequencer.update(1.0, None)
        self.assertTrue(sequencer.done)
        self.assertEqual((self.states[-1].state, self.states[-1].state_progress, self.states[-1].done), (0, 1.0, True))
        self.log.clear()
        sequencer.update(2.0, None)
        self.assertEqual(self.log, [])

    def test_a_goto_starts_again_from_done(self) -> None:
        sequencer = self.machine({0: [after(1.0, FINAL)], 1: []})
        sequencer.update(0.0, None)
        sequencer.update(1.0, None)
        sequencer.goto(1)
        sequencer.update(1.1, None)
        self.assertFalse(sequencer.done)
        self.assertEqual(sequencer.state, 1)

    def test_state_progress_is_elapsed_over_its_after_time(self) -> None:
        sequencer = self.machine({0: [after(2.0, 1)], 1: []})
        sequencer.update(0.0, None)
        sequencer.update(0.5, None)
        self.assertAlmostEqual(self.states[-1].state_progress, 0.25)

    def test_a_state_knows_where_it_came_from(self) -> None:
        sequencer = self.machine({0: [after(0.0, 1)], 1: []})
        sequencer.update(0.0, None)
        self.assertIsNone(sequencer._states[0].prev)
        sequencer.update(0.1, None)
        self.assertEqual(sequencer._states[1].prev, 0)


if __name__ == '__main__':
    unittest.main()
