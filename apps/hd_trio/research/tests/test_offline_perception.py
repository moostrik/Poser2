"""The offline pass's sets: each camera's frames of one moment together, every frame once, in capture order."""

import unittest

from apps.hd_trio.research.offline_perception import sets


class SetsTest(unittest.TestCase):
    def test_frames_within_half_a_period_make_one_set(self) -> None:
        period = 1.0 / 23.0
        found = sets({0: [0.0, period, 2 * period], 1: [0.01, period + 0.01], 2: [period * 0.9, 2 * period]}, 23.0)
        self.assertEqual(found, [{0: 0, 1: 0}, {0: 1, 1: 1, 2: 0}, {0: 2, 2: 1}])

    def test_every_frame_is_in_one_set(self) -> None:
        times = {0: [i * 0.04 for i in range(50)], 1: [i * 0.0437 for i in range(46)], 2: [0.5 + i * 0.05 for i in range(30)]}
        found = sets(times, 23.0)
        for cam_id, frames in times.items():
            self.assertEqual([s[cam_id] for s in found if cam_id in s], list(range(len(frames))))


if __name__ == '__main__':
    unittest.main()
