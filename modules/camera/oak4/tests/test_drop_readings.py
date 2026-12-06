"""The OAK4's drops on the panel: a frame the slot join drops, a frame's crops or poses that never came, and a video
frame sent without its depth, each count in its drops. Runs without a device. On a depthai 3 install (`.venv`)."""

import time
import struct
import unittest
from unittest.mock import MagicMock

import depthai as dai

from modules.camera import CameraPose, CameraSettings, CameraTracklet, ImuSettings
from modules.camera.oak4 import DepthSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.depth_match import WAITING, DepthMatch
from modules.camera.oak4.stages.depth import DEPTH_STREAM, CONFIDENCE_STREAM
from modules.camera.oak4.stages.pose_crop import CROP_FORMAT, POSE_FORMAT
from modules.camera.oak4.stages.pose_gather import PoseGatherReceiver
from modules.camera.oak4.stages.slot_join import SlotJoinReceiver
from modules.camera.oak4.stages.tracker import TrackerReceiver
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


def tally() -> int:
    """The drops in the tally since the start of the test."""
    return DropWarning.recent(time.perf_counter())


class DropReadingsTest(unittest.TestCase):
    def setUp(self) -> None:
        DropWarning.clear()
        self.addCleanup(DropWarning.clear)

    def test_a_frame_the_join_drops_shows_in_the_readings(self) -> None:
        drops = DropWarning('Camera 0', 'tracklets')
        receiver = SlotJoinReceiver(0, drops, DropWarning('Camera 0', 'crops'), lambda *_: None, 0.0)
        receiver.join.put_tracklets(1, 0.0, [])                 # its crop list never comes
        receiver.join.put_crops(2, 1.0, [])
        self.assertEqual((tally(), drops.total), (1, 1))

    def test_a_lost_pose_message_is_counted_and_the_tracklets_keep_their_slots(self) -> None:
        tracklets: list[tuple[list[CameraTracklet], float]] = []
        poses: list[tuple[list[CameraPose], float]] = []
        joins = SlotJoinReceiver(0, DropWarning('Camera 0', 'tracklets'), DropWarning('Camera 0', 'crops'),
                                 lambda found, timestamp, arrival, players: tracklets.append((found, timestamp)), 0.0)
        pose_drops = DropWarning('Camera 0', 'poses')
        gather = PoseGatherReceiver(0, pose_drops, lambda found, timestamp: poses.append((found, timestamp)), 0.0)
        whole = (0.5, 0.5, 1.0, 1.0)
        for number in range(3):
            stamp = dai.Clock.now()
            joins.crops('', message(number, struct.pack(CROP_FORMAT, 2, 7, *whole), stamp))
            found = MagicMock(id=7, status=dai.Tracklet.TrackingStatus.TRACKED, age=5)
            found.roi.x = found.roi.y = found.roi.width = found.roi.height = 0.25
            joins.tracklets('', message(number, b'', stamp, tracklets=[found]))
            if number != 1:                                     # its pose message never comes
                gather.poses('', message(number, struct.pack(POSE_FORMAT, 2, 7, *whole, *[0.5] * 51), stamp))
        self.assertEqual([[t.track_id for t in each] for each, _ in tracklets], [[2]] * 3)
        self.assertEqual([[p.track_id for p in each] for each, _ in poses], [[2], [2]])
        self.assertEqual([timestamp for _, timestamp in poses], [tracklets[0][1], tracklets[2][1]])
        self.assertEqual((tally(), pose_drops.total), (1, 1))

    def test_a_frame_whose_crop_list_never_came_is_counted(self) -> None:
        drops = DropWarning('Camera 0', 'crops')
        receiver = SlotJoinReceiver(0, DropWarning('Camera 0', 'tracklets'), drops, lambda *_: None, 0.0)
        for number in (7, 9, 10):
            receiver.crops('', message(number, b'', dai.Clock.now()))
        self.assertEqual((tally(), drops.total), (1, 1))

    def test_with_the_detector_alone_a_frame_without_tracklets_is_counted(self) -> None:
        drops = DropWarning('Camera 0', 'tracklets')
        receiver = TrackerReceiver(0, drops, lambda *_: None, 0.0)
        for number in (4, 5, 8):
            receiver.tracklets('', message(number, b'', dai.Clock.now(), tracklets=[]))
        self.assertEqual((tally(), drops.total), (2, 2))

    def test_a_depth_frame_before_the_lens_is_known_does_not_go_out(self) -> None:
        camera = Camera(CameraSettings(), depth=DepthSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        sent: list = []
        camera.add_frame_callback(sent.append)
        assert camera.depth is not None
        camera.depth.depth(DEPTH_STREAM, depth_group())
        self.assertEqual(sent, [])

    def test_a_frame_without_its_depth_is_the_camera_s_drop(self) -> None:
        camera = Camera(CameraSettings(), cam_id=2, depth=DepthSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        assert camera.depth is not None
        camera.depth.enabled = True
        for number in range(WAITING + 1):
            camera.depth.video(number * FRAME)
        self.assertEqual((tally(), camera.depth_drops.total), (1, 1))


class DepthMatchTest(unittest.TestCase):
    def test_a_depth_for_every_frame_counts_none(self) -> None:
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        for i in range(10):
            match.video(i * FRAME)
            if i:
                match.depth((i - 1) * FRAME)            # depth trails its frame by about one
        match.depth(9 * FRAME)
        self.assertEqual(sum(told), 0)

    def test_a_depth_takes_its_video_frame_s_stamp(self) -> None:
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        match.video(1.0)
        self.assertEqual(match.depth(1.0 + 0.00011), 1.0)   # the depth's own stamp, 0.11 ms from its frame's

    def test_a_frame_without_depth_counts_once_a_later_depth_came(self) -> None:
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        match.video(0.0)                                # its depth never comes
        match.video(FRAME)
        self.assertEqual(match.depth(FRAME), FRAME)
        self.assertEqual(sum(told), 1)

    def test_a_depth_whose_frame_never_came_is_counted(self) -> None:
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        self.assertIsNone(match.depth(1.0))
        self.assertEqual(sum(told), 1)

    def test_a_frame_counts_once_newer_frames_came_without_any_depth(self) -> None:
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        for i in range(WAITING):
            match.video(i * FRAME)
        self.assertEqual(told, [])
        match.video(WAITING * FRAME)
        match.video((WAITING + 1) * FRAME)
        self.assertEqual(told, [1, 1])    # each increase

    def test_the_count_stays_over_a_close(self) -> None:
        told: list[int] = []
        match = DepthMatch(on_dropped=told.append)
        match.video(0.0)
        match.depth(FRAME)                              # frame 0 never had its depth, and this depth no frame
        match.video(2 * FRAME)
        match.clear()
        self.assertEqual(sum(told), 2)              # the frame waiting at the close does not count


if __name__ == '__main__':
    unittest.main()
