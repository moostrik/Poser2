"""`BackBuffer`: a moment held is every camera's capture of it, moved to a new time together; a moment with a camera
missing, out of the length or from before a clear is not held."""

import unittest
from unittest.mock import patch

import numpy as np

from modules.recording import Capture, Picture
from modules.recording.capture import SourceFrame
from modules.recording.player.back_buffer import BackBuffer, capture_bytes

FPS: float = 10.0


def capture(cam_id: int, frame: int, timestamp: float, image: np.ndarray | None = None) -> Capture:
    picture = Picture(image if image is not None else np.zeros((4, 4), np.uint8))
    return Capture(cam_id, timestamp, SourceFrame(0, frame), {'color': picture}, {'color': None}, {}, {})


class BackBufferTest(unittest.TestCase):
    def setUp(self) -> None:
        self.buffer = BackBuffer(1.0, FPS, 2)       # 10 frames

    def play(self, frames: range, start: float = 100.0, skew: float = 0.01) -> None:
        for frame in frames:
            self.buffer.add(capture(0, frame, start + frame / FPS))
            self.buffer.add(capture(1, frame, start + frame / FPS + skew))

    def test_a_moment_held_is_every_camera_s_capture_moved_together(self) -> None:
        self.play(range(5))
        moment = self.buffer.moment(0, 3, 500.0)
        assert moment is not None
        self.assertEqual([(c.cam_id, c.source_frame.number) for c in moment], [(0, 3), (1, 3)])
        self.assertAlmostEqual(moment[0].timestamp, 500.0)
        self.assertAlmostEqual(moment[1].timestamp, 500.01)

    def test_only_the_length_is_held(self) -> None:
        self.play(range(25))
        self.assertIsNone(self.buffer.moment(0, 14, 0.0))
        self.assertIsNotNone(self.buffer.moment(0, 15, 0.0))

    def test_a_moment_without_another_camera_s_capture_is_not_held(self) -> None:
        self.play(range(3))
        self.buffer.add(capture(0, 3, 100.3))
        self.assertIsNone(self.buffer.moment(0, 3, 0.0))

    def test_another_play_s_capture_is_not_of_the_moment_and_a_jump_keeps_what_is_held(self) -> None:
        self.play(range(3))
        self.buffer.new_play()
        self.buffer.add(capture(0, 7, 100.0))          # on a new clock: camera 1's frame 0 has its time
        self.assertIsNone(self.buffer.moment(0, 7, 0.0))
        self.assertIsNotNone(self.buffer.moment(0, 1, 0.0))

    def test_a_clear_holds_nothing(self) -> None:
        self.play(range(3))
        self.buffer.clear()
        self.assertIsNone(self.buffer.moment(0, 1, 0.0))

    def test_the_length_fits_a_quarter_of_the_free_memory(self) -> None:
        class Memory:
            available: int = 4 * 2 * 16 * 3        # a quarter holds 3 moments of two 16-byte captures
        with patch('psutil.virtual_memory', return_value=Memory()):
            self.play(range(10))
        self.assertEqual(self.buffer.length, 3)

    def test_a_gray_view_counts_the_whole_buffer_it_is_a_view_of(self) -> None:
        nv12 = np.frombuffer(bytearray(24), np.uint8)
        gray = nv12[:16].reshape(4, 4)
        self.assertEqual(capture_bytes(capture(0, 0, 0.0, gray)), 24)


if __name__ == '__main__':
    unittest.main()
