"""The OAK4's drops on the panel: a frame the keypoint join drops, and a video frame sent without its depth, each count
in the camera's readings. Runs without a device. On a depthai 3 install (`.venv`)."""

import unittest
from unittest.mock import MagicMock

import depthai as dai

from modules.camera import ModelChain
from modules.camera.oak4 import Oak4CameraSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.depth_match import WAITING, DepthMatch
from modules.camera.oak4.pipeline import DEPTH_STREAM, CONFIDENCE_STREAM

FRAME: float = 1.0 / 60.0


def depth_group() -> MagicMock:
    """A depth message group as the depth queue hands it over, captured now."""
    frame = MagicMock()
    frame.getTimestamp.return_value = dai.Clock.now()
    return MagicMock(**{'__getitem__.side_effect': lambda name: {DEPTH_STREAM: frame, CONFIDENCE_STREAM: frame}[name]})


class DropReadingsTest(unittest.TestCase):
    def test_a_frame_the_join_drops_shows_in_the_readings(self) -> None:
        camera = Camera(Oak4CameraSettings(model_chain=ModelChain.TWO_MODELS))
        assert camera.keypoint_join is not None
        camera.keypoint_join.put_tracklets(1, 0.0, [], [])              # its keypoints never come
        camera.keypoint_join.put_keypoints(1 + camera.keypoint_join.keep + 1, 1.0, [], [])
        self.assertEqual(camera.readings.dropped_tracklets, 1)

    def test_a_depth_frame_before_the_lens_is_known_does_not_go_out(self) -> None:
        camera = Camera(Oak4CameraSettings())
        sent: list = []
        camera.add_frame_callback(sent.append)
        camera._depth_callback(DEPTH_STREAM, depth_group())
        self.assertEqual(sent, [])


class DepthMatchTest(unittest.TestCase):
    def test_a_depth_for_every_frame_counts_none(self) -> None:
        match = DepthMatch()
        for i in range(10):
            match.video(i * FRAME)
            if i:
                match.depth((i - 1) * FRAME)            # depth trails its frame by about one
        self.assertEqual(match.depth(9 * FRAME), 0)

    def test_a_frame_without_depth_counts_once_a_later_depth_came(self) -> None:
        match = DepthMatch()
        match.video(0.0)
        match.video(FRAME)                              # its depth never comes
        self.assertEqual(match.depth(FRAME), 0 + 1)

    def test_a_frame_counts_once_newer_frames_came_without_any_depth(self) -> None:
        match = DepthMatch()
        for i in range(WAITING):
            self.assertEqual(match.video(i * FRAME), 0)
        self.assertEqual(match.video(WAITING * FRAME), 1)

    def test_the_count_stays_over_a_close(self) -> None:
        match = DepthMatch()
        match.video(0.0)
        match.depth(FRAME)
        match.video(2 * FRAME)
        match.clear()
        self.assertEqual(match.depth(10.0), 1)          # the frame waiting at the close does not count


if __name__ == '__main__':
    unittest.main()
