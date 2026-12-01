"""The OAK4's drops on the panel: a frame the slot join drops, a frame's crops or poses that never came, and a video frame sent without its depth, each count
in the camera's readings. Runs without a device. On a depthai 3 install (`.venv`)."""

import struct
import unittest
from unittest.mock import MagicMock

import depthai as dai

from modules.camera import CameraCrops, CameraPoses, CameraTracklets, ModelChain
from modules.camera.oak4 import Oak4CameraSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.depth_match import WAITING, DepthMatch
from modules.camera.oak4.pipeline import DEPTH_STREAM, CONFIDENCE_STREAM
from modules.camera.oak4.pose_crop import CROP_FORMAT, CROPS_FORMAT, POSE_FORMAT
from modules.tracker import PerCamTrackerSettings
from modules.utils import DropWarning

FRAME: float = 1.0 / 60.0


def depth_group() -> MagicMock:
    """A depth message group as the depth queue hands it over, captured now."""
    frame = MagicMock()
    frame.getTimestamp.return_value = dai.Clock.now()
    return MagicMock(**{'__getitem__.side_effect': lambda name: {DEPTH_STREAM: frame, CONFIDENCE_STREAM: frame}[name]})


def message(number: int, data: bytes, timestamp, **attributes) -> MagicMock:
    """A device's message of frame `number`."""
    return MagicMock(**{'getData.return_value': data, 'getSequenceNum.return_value': number,
                        'getTimestamp.return_value': timestamp}, **attributes)


def tally() -> dict[str, int]:
    """The drops per stage since the start of the test."""
    return {stage: count.total for stage, count in DropWarning.counts(0.0).items()}


class DropReadingsTest(unittest.TestCase):
    def setUp(self) -> None:
        DropWarning.clear()
        self.addCleanup(DropWarning.clear)

    def test_a_frame_the_join_drops_shows_in_the_readings(self) -> None:
        camera = Camera(Oak4CameraSettings(), model_chain=ModelChain.TWO_MODELS, detector=MagicMock(),
                        tracker=PerCamTrackerSettings(), crop=MagicMock())
        assert camera.slot_join is not None
        camera.slot_join.put_tracklets(1, 0.0, [])              # its crop list never comes
        camera.slot_join.put_crops(2, 1.0, [])
        self.assertEqual(camera.readings.dropped_tracklets, 1)
        self.assertEqual((tally(), camera.tracklet_drops.total), ({'Camera 0': 1}, 1))

    def test_a_lost_pose_message_is_counted_and_the_tracklets_keep_their_slots(self) -> None:
        camera = Camera(Oak4CameraSettings(), model_chain=ModelChain.TWO_MODELS, detector=MagicMock(),
                        tracker=PerCamTrackerSettings(), crop=MagicMock())
        tracklets: list[CameraTracklets] = []
        poses: list[CameraPoses] = []
        camera.add_tracklet_callback(tracklets.append)
        camera.add_poses_callback(poses.append)
        camera.running = True
        whole = (0.5, 0.5, 1.0, 1.0)
        for number in range(3):
            stamp = dai.Clock.now()
            crops = message(number, struct.pack(CROPS_FORMAT, True) + struct.pack(CROP_FORMAT, 2, 7, *whole), stamp)
            camera._crops_callback('', crops)
            found = MagicMock(id=7, status=dai.Tracklet.TrackingStatus.TRACKED, age=5)
            found.roi.x = found.roi.y = found.roi.width = found.roi.height = 0.25
            camera._tracker_callback('', message(number, b'', stamp, tracklets=[found]))
            if number != 1:                                     # its pose message never comes
                posed = number == 0                             # and frame 2's crops are not cut
                camera._poses_callback('', message(number, struct.pack(POSE_FORMAT, 2, 7, posed, *[0.5] * 51), stamp))
        self.assertEqual([[t.track_id for t in each.tracklets] for each in tracklets], [[2]] * 3)
        self.assertEqual([[p.track_id for p in each.poses] for each in poses], [[2], []])
        self.assertEqual([each.timestamp for each in poses], [tracklets[0].timestamp, tracklets[2].timestamp])
        self.assertEqual((camera.readings.dropped_poses, camera.readings.dropped_tracklets, camera.readings.dropped_crops), (1, 0, 0))
        self.assertEqual((tally(), camera.pose_drops.total), ({'Camera 0': 1}, 1))

    def test_a_frame_whose_crops_never_came_is_counted_and_one_not_cut_is_handed_on(self) -> None:
        camera = Camera(Oak4CameraSettings())
        sent: list[CameraCrops] = []
        camera.add_crops_callback(sent.append)
        camera.running = True
        for number, cut in ((7, True), (9, True), (10, False)):
            message = MagicMock(**{'getData.return_value': struct.pack(CROPS_FORMAT, cut),
                                   'getSequenceNum.return_value': number, 'getTimestamp.return_value': dai.Clock.now()})
            camera._crops_callback('', message)
        self.assertEqual(([each.cut for each in sent], camera.readings.dropped_crops), ([True, True, False], 1))
        self.assertEqual((tally(), camera.crop_drops.total), ({'Camera 0': 1}, 1))

    def test_with_the_detector_alone_a_frame_without_tracklets_is_counted(self) -> None:
        camera = Camera(Oak4CameraSettings(), model_chain=ModelChain.DETECTOR, detector=MagicMock())
        for number in (4, 5, 8):
            camera._tracker_callback('', message(number, b'', dai.Clock.now(), tracklets=[]))
        self.assertEqual(camera.readings.dropped_tracklets, 2)
        self.assertEqual((tally(), camera.tracklet_drops.total), ({'Camera 0': 2}, 2))

    def test_a_depth_frame_before_the_lens_is_known_does_not_go_out(self) -> None:
        camera = Camera(Oak4CameraSettings())
        sent: list = []
        camera.add_frame_callback(sent.append)
        camera.depth.depth(DEPTH_STREAM, depth_group())
        self.assertEqual(sent, [])

    def test_a_frame_without_its_depth_is_the_camera_s_drop(self) -> None:
        camera = Camera(Oak4CameraSettings(), cam_id=2)
        camera.depth.enabled = True
        for number in range(WAITING + 1):
            camera.depth.video(number * FRAME)
        self.assertEqual((tally(), camera.depth_drops.total), ({'Camera 2': 1}, 1))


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
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        for i in range(WAITING):
            match.video(i * FRAME)
        self.assertEqual((match.dropped, told), (0, []))
        match.video(WAITING * FRAME)
        match.video((WAITING + 1) * FRAME)
        self.assertEqual((match.dropped, told), (2, [1, 1]))    # each increase

    def test_the_count_stays_over_a_close(self) -> None:
        match = DepthMatch()
        match.video(0.0)
        match.depth(FRAME)                              # frame 0 never had its depth, and this depth no frame
        match.video(2 * FRAME)
        match.clear()
        self.assertEqual(match.dropped, 2)              # the frame waiting at the close does not count


if __name__ == '__main__':
    unittest.main()
