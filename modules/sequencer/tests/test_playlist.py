"""Playlist: the order, loop, next, stop, a change while it plays, and its progress."""

import unittest

from modules.sequencer import Playlist, SequencerState


class PlaylistTest(unittest.TestCase):
    def setUp(self) -> None:
        self.order: list[int] = [0, 1, 2]
        self.durations: dict[int, float] = {0: 1.0, 1: 2.0, 2: 1.0, 3: 5.0}
        self.loop = False
        self.playlist = Playlist(range(4), lambda: self.order, lambda s: self.durations[s], lambda: self.loop)
        self.states: list[SequencerState] = []
        self.playlist.add_state_callback(self.states.append)

    def last(self) -> SequencerState:
        return self.states[-1]

    def test_it_starts_done_on_the_last_state(self) -> None:
        self.playlist.update(0.0)
        self.assertEqual((self.last().state, self.last().done), (2, True))
        self.assertEqual(self.playlist.progress(self.last()), 1.0)

    def test_the_states_follow_in_order_and_the_last_ends_it(self) -> None:
        self.playlist.update(0.0)
        self.playlist.start()
        seen = []
        for tick in range(0, 50):
            self.playlist.update(0.1 * tick + 0.1)
            seen.append(self.last().state)
        self.assertEqual(sorted(set(seen)), [0, 1, 2])
        self.assertEqual(seen, sorted(seen))
        self.assertTrue(self.last().done)

    def test_loop_goes_back_to_the_first(self) -> None:
        self.loop = True
        self.playlist.update(0.0)
        self.playlist.start()
        self.playlist.update(0.0)
        self.playlist.update(1.0)
        self.playlist.update(3.0)
        self.playlist.update(4.0)
        self.assertEqual((self.last().state, self.last().done), (0, False))

    def test_next_skips_to_the_next_state(self) -> None:
        self.playlist.update(0.0)
        self.playlist.start()
        self.playlist.update(0.1)
        self.playlist.next()
        self.playlist.update(0.2)
        self.assertEqual(self.last().state, 1)

    def test_stop_ends_on_the_last_state_as_if_it_had_run_out(self) -> None:
        self.playlist.update(0.0)
        self.playlist.start()
        self.playlist.update(0.1)
        self.playlist.stop()
        self.playlist.update(0.2)
        self.assertEqual((self.last().state, self.last().done), (2, True))
        self.assertEqual(self.playlist.progress(self.last()), 1.0)

    def test_zero_seconds_go_on_at_once(self) -> None:
        self.durations[0] = 0.0
        self.playlist.update(0.0)
        self.playlist.start()
        self.playlist.update(0.1)
        self.assertEqual(self.last().state, 1)

    def test_a_change_of_the_list_counts_from_the_next_transition(self) -> None:
        self.playlist.update(0.0)
        self.playlist.start()
        self.playlist.update(0.1)
        self.order = [0, 3, 2]
        self.playlist.update(1.2)
        self.assertEqual(self.last().state, 3)

    def test_progress_is_the_seconds_before_plus_the_elapsed_over_the_total(self) -> None:
        self.playlist.update(0.0)
        self.playlist.start()
        self.playlist.update(0.0)
        self.playlist.update(1.0)
        self.playlist.update(2.0)
        self.assertEqual(self.last().state, 1)
        self.assertAlmostEqual(self.playlist.progress(self.last()), 0.5)


if __name__ == '__main__':
    unittest.main()
