"""The OAK4's drops on the panel: a frame the keypoint join drops, and a video frame sent without its depth, each count
in the camera's readings. Runs without a device. On a depthai 3 install (`.venv`)."""

import struct
import unittest
from unittest.mock import MagicMock

import depthai as dai

from modules.camera import CameraCrops, ModelChain
from modules.camera.oak4 import Oak4CameraSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.depth_match import WAITING, DepthMatch
from modules.camera.oak4.pipeline import DEPTH_STREAM, CONFIDENCE_STREAM
from modules.camera.oak4.pose_crop import CROPS_FORMAT
from modules.tracker import PerCamTrackerSettings

FRAME: float = 1.0 / 60.0


def depth_group() -> MagicMock:
    """A depth message group as the depth queue hands it over, captured now."""
    frame = MagicMock()
    frame.getTimestamp.return_value = dai.Clock.now()
    return MagicMock(**{'__getitem__.side_effect': lambda name: {DEPTH_STREAM: frame, CONFIDENCE_STREAM: frame}[name]})


class DropReadingsTest(unittest.TestCase):
    def test_a_frame_the_join_drops_shows_in_the_readings(self) -> None:
        camera = Camera(Oak4CameraSettings(), model_chain=ModelChain.TWO_MODELS, detector=MagicMock(),
                        tracker=PerCamTrackerSettings(), crop=MagicMock())
        assert camera.keypoint_join is not None
        camera.keypoint_join.put_tracklets(1, 0.0, [])              # its keypoints never come
        camera.keypoint_join.put_keypoints(2, 1.0, {})
        self.assertEqual(camera.readings.dropped_tracklets, 1)

    def test_a_frame_whose_crops_never_came_is_counted_and_one_not_cut_is_handed_on(self) -> None:
        camera = Camera(Oak4CameraSettings())
        sent: list[CameraCrops] = []
        camera.add_crops_callback(sent.append)
        camera.running = True
        for number, cut in ((7, True), (9, True), (10, False)):
            message = MagicMock(**{'getData.return_value': struct.pack(CROPS_FORMAT, cut),
                                   'getSequenceNum.return_value': number, 'getTimestamp.return_value': dai.Clock.now()})
            camera._crops_callback('', message)
        self.assertEqual(([each.crops for each in sent], camera.readings.dropped_crops), ([[], [], None], 1))

    def test_a_depth_frame_before_the_lens_is_known_does_not_go_out(self) -> None:
        camera = Camera(Oak4CameraSettings())
        sent: list = []
        camera.add_frame_callback(sent.append)
        camera.depth.depth(DEPTH_STREAM, depth_group())
        self.assertEqual(sent, [])


class DepthMatchTest(unittest.TestCase):
    def test_a_depth_for_every_frame_counts_none(self) -> None:
        match = DepthMatch()
        for i in range(10):
            match.video(i * FRAME)
            if i:
                match.depth((i - 1) * FRAME)            # depth trails its frame by about one
        match.depth(9 * FRAME)
        self.assertEqual(match.dropped, 0)

    def test_a_depth_takes_its_video_frame_s_stamp(self) -> None:
        match = DepthMatch()
        match.video(1.0)
        self.assertEqual(match.depth(1.0 + 0.00011), 1.0)   # the depth's own stamp, 0.11 ms from its frame's

    def test_a_frame_without_depth_counts_once_a_later_depth_came(self) -> None:
        match = DepthMatch()
        match.video(0.0)                                # its depth never comes
        match.video(FRAME)
        self.assertEqual(match.depth(FRAME), FRAME)
        self.assertEqual(match.dropped, 1)

    def test_a_depth_whose_frame_never_came_is_counted(self) -> None:
        match = DepthMatch()
        self.assertIsNone(match.depth(1.0))
        self.assertEqual(match.dropped, 1)

    def test_a_frame_counts_once_newer_frames_came_without_any_depth(self) -> None:
        match = DepthMatch()
        for i in range(WAITING):
            self.assertEqual(match.video(i * FRAME), 0)
        self.assertEqual(match.video(WAITING * FRAME), 1)

    def test_the_count_stays_over_a_close(self) -> None:
        match = DepthMatch()
        match.video(0.0)
        match.depth(FRAME)                              # frame 0 never had its depth, and this depth no frame
        match.video(2 * FRAME)
        match.clear()
        self.assertEqual(match.dropped, 2)              # the frame waiting at the close does not count


if __name__ == '__main__':
    unittest.main()
