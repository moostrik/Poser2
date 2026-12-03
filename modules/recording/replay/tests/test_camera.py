"""Tests for the replay camera: the clip frames become stamped contract frames, held back by their recorded latency, the
recorded tracklets play theirs after their frame, and the readings follow."""

import time
import unittest
from unittest.mock import patch

import numpy as np

from modules.camera import CameraTracklet, ClipFrame, FrameReadings, FrameType, RigCameraReadings, SourceFrame, TrackingStatus
from modules.recording import FrameMetadata
from modules.recording.chunk import ChunkInfo
from modules.recording.replay import Camera
from modules.utils import Rect


class FakePlayer:
    def __init__(self) -> None:
        self.callbacks = []
        self.jump_callbacks = []
        self.nv12 = False

    def add_frame_callback(self, callback) -> None:
        self.callbacks.append(callback)

    def add_jump_callback(self, callback) -> None:
        self.jump_callbacks.append(callback)

    def jump(self) -> None:
        for c in self.jump_callbacks:
            c()

    def get_chunk_info(self, cam_id: int) -> None:
        return None

    def push(self, cam_id: int, image: np.ndarray, frame_type: FrameType = FrameType.VIDEO, captured: float | None = None,
             metadata: FrameMetadata | None = None, confidence: np.ndarray | None = None) -> None:
        for c in self.callbacks:
            c(ClipFrame(cam_id, frame_type, image, confidence, metadata, captured,
                        metadata.readings if metadata is not None else None, SourceFrame(0, 0)))


class ReplayCameraTest(unittest.TestCase):
    def setUp(self) -> None:
        self.readings = RigCameraReadings()
        self.readings.initialize()
        self.player = FakePlayer()
        self.camera = Camera(self.player, self.readings, cam_id=1)
        self.frames = []
        self.camera.add_frame_callback(self.frames.append)
        self.camera.start()

    def tearDown(self) -> None:
        self.camera.stop()
        self.camera.join(1.0)

    def come(self, count: int) -> None:
        """Waits for `count` frames, which go out on the camera's thread."""
        self.assertTrue(wait_for(lambda: len(self.frames) >= count))

    def test_a_clip_frame_of_this_camera_is_stamped_and_handed_over(self) -> None:
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        before = time.perf_counter()
        self.player.push(0, image)          # another camera's frame
        self.player.push(1, image)
        self.come(1)
        self.assertEqual(len(self.frames), 1)
        self.assertEqual(self.frames[0].cam_id, 1)
        self.assertIs(self.frames[0].image, image)
        self.assertGreaterEqual(self.frames[0].timestamp, before)
        self.assertTrue(self.camera.connected)

    def test_it_runs_from_its_start_to_its_stop(self) -> None:
        self.assertTrue(self.readings.running)
        self.camera.stop()
        self.assertFalse(self.readings.running)

    def test_a_frame_is_stamped_with_its_capture_on_the_play_s_clock(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=12.5)
        self.come(1)
        self.assertEqual(self.frames[0].timestamp, 12.5)
        assert self.frames[0].arrival is not None
        self.assertGreater(self.frames[0].arrival, 12.5)

    def test_without_info_its_frames_are_straight_and_not_straightened_again_and_its_depth_is_on_its_own_view(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=12.5)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH, captured=12.5)
        self.come(2)
        self.assertEqual([(f.reprojection, f.mirror, f.straightened) for f in self.frames], [(None, False, True), (None, False, False)])

    def test_a_recorded_frame_s_depth_takes_its_video_s_time(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8))
        time.sleep(0.003)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH)
        self.come(2)
        self.assertEqual([f.kind for f in self.frames], [FrameType.VIDEO, FrameType.DEPTH])
        self.assertEqual(self.frames[1].timestamp, self.frames[0].timestamp)

    def test_a_recorded_depth_carries_its_confidence_and_one_without_none(self) -> None:
        confidence = np.full((4, 6), 200, np.uint8)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH, confidence=confidence)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH)
        self.come(2)
        self.assertIs(self.frames[0].confidence, confidence)
        self.assertIsNone(self.frames[1].confidence)

    def test_stopped_it_emits_nothing(self) -> None:
        self.camera.stop()
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8))
        time.sleep(0.05)
        self.assertEqual(self.frames, [])
        self.assertFalse(self.camera.connected)

    def push_recorded(self, captured: float, latency: float | None, depth: bool = False) -> None:
        metadata = FrameMetadata(10.0, video_latency=latency)
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=captured, metadata=metadata)
        if depth:
            self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH, captured=captured, metadata=metadata)

    def test_a_frame_goes_out_its_recorded_latency_after_its_capture_its_depth_with_it(self) -> None:
        captured = time.perf_counter()
        self.push_recorded(captured, 0.04, depth=True)
        self.assertEqual(self.frames, [])
        self.come(2)
        self.assertEqual([f.kind for f in self.frames], [FrameType.VIDEO, FrameType.DEPTH])
        for frame in self.frames:
            assert frame.arrival is not None
            self.assertEqual(frame.timestamp, captured)
            self.assertGreaterEqual(frame.arrival, captured + 0.04)
            self.assertLess(frame.arrival, captured + 0.06)

    def test_frames_go_out_in_capture_order_where_a_later_one_s_latency_is_the_shorter(self) -> None:
        captured = time.perf_counter()
        self.push_recorded(captured, 0.08, depth=True)
        self.push_recorded(captured + 0.01, 0.0, depth=True)
        self.push_recorded(captured + 0.02, None)                  # without a recorded latency at once, after them
        self.come(5)
        self.assertEqual([f.timestamp - captured for f in self.frames], sorted(f.timestamp - captured for f in self.frames))
        self.assertGreaterEqual(self.frames[2].arrival, captured + 0.08)
        self.assertEqual([f.kind for f in self.frames], [FrameType.VIDEO, FrameType.DEPTH, FrameType.VIDEO, FrameType.DEPTH, FrameType.VIDEO])

    def test_a_jump_clears_the_waiting_frames_and_their_last_moment(self) -> None:
        captured = time.perf_counter()
        self.push_recorded(captured, 5.0)
        self.player.jump()
        self.push_recorded(captured + 0.01, 0.02)
        self.come(1)
        time.sleep(0.05)
        self.assertEqual([f.timestamp for f in self.frames], [captured + 0.01])
        self.assertLess(self.frames[0].arrival, captured + 0.5)

    def test_what_the_readings_show_follows_as_the_frame_goes_out(self) -> None:
        info = ChunkInfo(6, 4, None, False, 50.0)
        with patch.object(self.player, 'get_chunk_info', return_value=info):
            self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=time.perf_counter(),
                             metadata=FrameMetadata(10.0, FrameReadings(12.0, 1.0, 8000, 400), 0.05))
        self.assertNotEqual(self.readings.tilt_measured, 12.0)
        self.come(1)
        self.assertEqual(self.readings.tilt_measured, 12.0)
        self.assertFalse(self.frames[0].straightened)               # the chunk's info as the frame came in


def recorded(timestamp: float, latency: float | None = 0.03, tracklets: bool = True) -> FrameMetadata:
    """A recorded frame's metadata with one tracklet of the camera's, `latency` after the capture."""
    found = [CameraTracklet(cam_id=0, id=5, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=9, timestamp=timestamp)]
    return FrameMetadata(timestamp, tracklets=found if tracklets else None, tracklet_latency=latency)


def wait_for(condition, seconds: float = 2.0) -> bool:
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.002)
    return condition()


class RecordedTrackletsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.readings = RigCameraReadings()
        self.readings.initialize()
        self.player = FakePlayer()
        self.camera = Camera(self.player, self.readings, cam_id=1)
        self.messages = []
        self.camera.add_tracklet_callback(lambda message: self.messages.append((time.perf_counter(), message)))
        self.camera.start()

    def tearDown(self) -> None:
        self.camera.stop()
        self.camera.join(1.0)

    def test_a_frame_s_tracklets_come_after_their_latency_with_its_stamp(self) -> None:
        captured = time.perf_counter()
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=captured, metadata=recorded(10.0, 0.03))
        self.assertTrue(wait_for(lambda: self.messages))
        came, message = self.messages[0]
        self.assertGreaterEqual(came, captured + 0.029)
        self.assertEqual((message.cam_id, message.timestamp, message.straightened), (1, captured, True))
        self.assertEqual((message.tracklets[0].cam_id, message.tracklets[0].id, message.tracklets[0].timestamp), (1, 5, captured))
        self.assertIsNotNone(message.arrival)
        self.assertEqual(self.readings.tracklets, 1)

    def test_a_frame_none_came_for_sends_none(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=time.perf_counter(), metadata=recorded(10.0, tracklets=False))
        time.sleep(0.05)
        self.assertEqual(self.messages, [])

    def test_a_jump_drops_what_waits(self) -> None:
        now = time.perf_counter()
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=now, metadata=recorded(10.0, 0.2))
        self.player.jump()                                                                                         # a seek
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=now + 0.01, metadata=recorded(2.0, 0.0))
        self.assertTrue(wait_for(lambda: self.messages))
        time.sleep(0.25)
        self.assertEqual([m.timestamp for _, m in self.messages], [now + 0.01])


def posed(poses: dict | None, latency: float | None = 0.03) -> FrameMetadata:
    return FrameMetadata(10.0, poses=poses, pose_latency=latency)


def pose(x: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """A recorded pose: its box and its points, in the box."""
    return np.array([0.2, 0.1, 0.6, 0.8], np.float32), np.full((17, 3), (x, 0.5, 0.9), np.float32)


class RecordedPosesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.readings = RigCameraReadings()
        self.readings.initialize()
        self.player = FakePlayer()
        self.camera = Camera(self.player, self.readings, cam_id=1)
        self.messages = []
        self.camera.add_poses_callback(lambda message: self.messages.append((time.perf_counter(), message)))
        self.camera.start()

    def tearDown(self) -> None:
        self.camera.stop()
        self.camera.join(1.0)

    def push(self, captured: float, metadata: FrameMetadata) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=captured, metadata=metadata)

    def come(self, count: int) -> None:
        self.assertTrue(wait_for(lambda: len(self.messages) >= count))

    def test_a_frame_s_poses_come_after_their_latency_as_the_camera_s_their_points_in_the_frame(self) -> None:
        captured = time.perf_counter()
        self.push(captured, posed({3: pose()}))
        self.come(1)
        came, message = self.messages[0]
        self.assertGreaterEqual(came, captured + 0.029)
        self.assertEqual((message.cam_id, message.timestamp, message.straightened), (1, captured, True))
        [found] = message.poses
        self.assertEqual(found.track_id, 3)
        np.testing.assert_allclose(found.keypoints, np.full((17, 3), (0.5, 0.5, 0.9)), atol=1e-6)
        np.testing.assert_allclose((found.box.x, found.box.y, found.box.width, found.box.height), (0.2, 0.1, 0.6, 0.8), atol=1e-6)

    def test_the_poses_are_counted(self) -> None:
        self.camera.update(time.perf_counter())
        self.assertEqual(self.readings.poses_fps, 0.0)
        now = time.perf_counter()
        self.push(now, posed({3: pose()}, 0.0))
        self.push(now + 0.01, posed({}, 0.0))
        self.come(2)
        self.camera.update(time.perf_counter())
        self.assertGreater(self.readings.poses_fps, 0.0)

    def test_a_missing_pose_has_no_box_and_no_points(self) -> None:
        missing = np.full(4, np.nan, np.float32), np.full((17, 3), (np.nan, np.nan, 0.0), np.float32)
        self.push(time.perf_counter(), posed({0: missing}))
        self.come(1)
        [found] = self.messages[0][1].poses
        self.assertIsNone(found.box)
        self.assertTrue(np.isnan(found.keypoints[:, :2]).all())

    def test_a_frame_without_an_entry_sends_none_and_an_empty_entry_an_empty_message(self) -> None:
        now = time.perf_counter()
        self.push(now, posed(None, None))
        self.push(now + 0.01, posed({}, 0.0))
        self.come(1)
        time.sleep(0.03)
        self.assertEqual([(message.timestamp, message.poses) for _, message in self.messages], [(now + 0.01, [])])

    def test_they_go_out_in_order_where_a_later_one_s_latency_is_the_shorter(self) -> None:
        now = time.perf_counter()
        self.push(now, posed({0: pose()}, 0.08))
        self.push(now + 0.01, posed({}, None))
        self.come(2)
        self.assertEqual([message.timestamp for _, message in self.messages], [now, now + 0.01])

    def test_a_jump_drops_what_waits(self) -> None:
        now = time.perf_counter()
        self.push(now, posed({0: pose()}, 0.2))
        time.sleep(0.03)
        self.player.jump()
        self.push(now + 0.01, posed({0: pose()}, 0.0))
        self.come(1)
        time.sleep(0.25)
        self.assertEqual([message.timestamp for _, message in self.messages], [now + 0.01])


if __name__ == '__main__':
    unittest.main()
