"""`PlayClock`: the recorded time of a play, one catch-up for two late readers, carried from chunk
to chunk."""

import unittest

from modules.recording import FrameMetadata
from modules.recording.player.play_clock import PlayClock


def frames(times: list[float], latency: float = 0.03) -> list[FrameMetadata]:
    return [FrameMetadata(t, video_latency=latency) for t in times]


class PlayClockTest(unittest.TestCase):
    def test_a_frame_comes_at_its_recorded_time_plus_its_latency(self) -> None:
        clock = PlayClock({0: frames([10.0, 10.02, 10.06])}, {0: 0})
        clock.start(100.0)
        self.assertAlmostEqual(clock.capture(0, 2) or 0.0, 100.06)
        self.assertAlmostEqual(clock.moment(0, 2) or 0.0, 100.09)

    def test_two_readers_late_for_one_stall_move_it_once(self) -> None:
        clock = PlayClock({0: frames([10.0, 10.02])}, {0: 0})
        clock.start(100.0)
        first = clock.catch_up(0, 1, 100.5)         # the color's reader: due at 100.05, 0.45 s late
        second = clock.catch_up(0, 1, 100.5)        # the depth's reader, late for the same stall
        self.assertAlmostEqual(first, 100.5)
        self.assertAlmostEqual(second, 100.5)
        self.assertAlmostEqual(clock.moment(0, 1) or 0.0, 100.5)

    def test_a_frame_is_stamped_on_the_origin_it_waited_on_when_another_camera_catches_up(self) -> None:
        clock = PlayClock({0: frames([10.0, 10.02], latency=0.019), 1: frames([10.0, 10.02], latency=0.019)},
                          {0: 0, 1: 0})
        clock.start(100.0)
        due = clock.moment(0, 1) or 0.0             # camera 0 waits for 100.039
        clock.catch_up(1, 1, 100.089)               # camera 1 is 50 ms late: the origin moves to 100.05
        stamp = clock.capture(0, 1) or 0.0          # camera 0 went out at 100.039
        self.assertAlmostEqual(stamp, 100.02)
        self.assertAlmostEqual(due - stamp, 0.019)  # its recorded latency before it went out, not after
        self.assertAlmostEqual(clock.capture(1, 1) or 0.0, 100.07)     # camera 1 on the moved origin
        self.assertAlmostEqual(clock.capture(0, 1) or 0.0, 100.07)     # read again: the clock as it stands

    def test_the_next_chunk_runs_on_from_the_one_before(self) -> None:
        first = PlayClock({0: frames([10.0, 10.02])}, {0: 0})
        first.start(100.0)
        second = PlayClock({0: frames([10.04, 10.06])}, {0: 0})
        second.carry_on(first, 200.0)
        self.assertAlmostEqual(second.capture(0, 0) or 0.0, 100.04)     # 20 ms after the last, as recorded

    def test_a_chunk_without_times_starts_anew(self) -> None:
        first = PlayClock({0: frames([10.0])}, {0: 0})
        first.start(100.0)
        second = PlayClock({}, {})
        second.carry_on(first, 200.0)
        self.assertIsNone(second.capture(0, 0))

    def test_cameras_start_at_the_earliest_first_frame(self) -> None:
        clock = PlayClock({0: frames([10.0, 10.02, 10.04]), 1: frames([10.01, 10.03])}, {0: 1, 1: 0})
        clock.start(100.0)
        self.assertAlmostEqual(clock.capture(1, 0) or 0.0, 100.0)       # camera 1's 10.01 is the base
        self.assertAlmostEqual(clock.capture(0, 1) or 0.0, 100.01)

    def test_a_catch_up_in_the_next_chunk_moves_the_one_ending_too(self) -> None:
        first = PlayClock({0: frames([10.0, 10.02])}, {0: 0})
        first.start(100.0)
        second = PlayClock({0: frames([10.04])}, {0: 0})
        second.carry_on(first, 200.0)
        second.catch_up(0, 0, 100.17)          # due at 100.07, 0.1 s late
        self.assertAlmostEqual(first.capture(0, 1) or 0.0, 100.12)

    def test_a_chunk_has_times_only_with_recorded_ones(self) -> None:
        self.assertTrue(PlayClock({0: frames([10.0])}, {0: 0}).has_times)
        self.assertFalse(PlayClock({}, {0: 0}, fps=20.0).has_times)

    def test_cameras_without_times_are_paced_together_at_fps(self) -> None:
        clock = PlayClock({}, {0: 0, 1: 5}, fps=20.0)
        clock.start(100.0)
        self.assertAlmostEqual(clock.capture(0, 3) or 0.0, 100.15)
        self.assertAlmostEqual(clock.capture(1, 8) or 0.0, 100.15)      # three frames from its first, as camera 0's third
        self.assertAlmostEqual(clock.moment(0, 3) or 0.0, 100.15)


if __name__ == '__main__':
    unittest.main()
