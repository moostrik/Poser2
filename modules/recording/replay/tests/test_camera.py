"""Tests for the replay camera: the clip frames become stamped contract frames, the recorded tracklets play their
recorded latency after their frame, and the readings follow."""

import time
import unittest

import numpy as np

from modules.camera import CameraTracklet, ClipFrame, FrameType, RigCameraReadings, SourceFrame, TrackingStatus
from modules.recording import FrameMetadata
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

    def test_a_clip_frame_of_this_camera_is_stamped_and_handed_over(self) -> None:
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        before = time.perf_counter()
        self.player.push(0, image)          # another camera's frame
        self.player.push(1, image)
        self.assertEqual(len(self.frames), 1)
        self.assertEqual(self.frames[0].cam_id, 1)
        self.assertIs(self.frames[0].image, image)
        self.assertGreaterEqual(self.frames[0].timestamp, before)
        self.assertTrue(self.camera.connected)

    def test_a_frame_is_stamped_with_its_capture_on_the_play_s_clock(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=12.5)
        self.assertEqual(self.frames[0].timestamp, 12.5)
        assert self.frames[0].arrival is not None
        self.assertGreater(self.frames[0].arrival, 12.5)

    def test_without_info_its_frames_are_straight_and_not_straightened_again_and_its_depth_is_on_its_own_view(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=12.5)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH, captured=12.5)
        self.assertEqual([(f.reprojection, f.mirror, f.straightened) for f in self.frames], [(None, False, True), (None, False, False)])

    def test_a_recorded_frame_s_depth_takes_its_video_s_time(self) -> None:
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8))
        time.sleep(0.003)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH)
        self.assertEqual([f.kind for f in self.frames], [FrameType.VIDEO, FrameType.DEPTH])
        self.assertEqual(self.frames[1].timestamp, self.frames[0].timestamp)

    def test_a_recorded_depth_carries_its_confidence_and_one_without_none(self) -> None:
        confidence = np.full((4, 6), 200, np.uint8)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH, confidence=confidence)
        self.player.push(1, np.zeros((4, 6), dtype=np.uint16), FrameType.DEPTH)
        self.assertIs(self.frames[0].confidence, confidence)
        self.assertIsNone(self.frames[1].confidence)

    def test_stopped_it_emits_nothing(self) -> None:
        self.camera.stop()
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8))
        self.assertEqual(self.frames, [])
        self.assertFalse(self.camera.connected)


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
        self.player.jump()                                                                                         # a loop
        self.player.push(1, np.zeros((4, 6, 3), dtype=np.uint8), captured=now + 0.01, metadata=recorded(2.0, 0.0))
        self.assertTrue(wait_for(lambda: self.messages))
        time.sleep(0.25)
        self.assertEqual([m.timestamp for _, m in self.messages], [now + 0.01])


if __name__ == '__main__':
    unittest.main()
