"""The replay camera: the camera's recorded tracks as a `CameraSource`, each producer's through its own `TrackReplay`.
A capture's frames go out stamped with its capture, each at its own recorded latency (a depth without one right behind
its color), with the reprojection a camera that did not straighten them adds and the tilt and roll it shows; its tracklets
after theirs, their arrival set; a jump drops what waits."""

import time
import unittest
from typing import Any, Callable
from unittest.mock import patch

import numpy as np

from modules.camera import (CAMERA_TRACK, COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, TRACKLETS_TRACK, CameraFrame,
                            CameraTrackCodec, CameraTracklet, CameraTracklets, FrameType, ImuReading, TrackingStatus,
                            TrackletTrackCodec, camera_row, replay)
from modules.camera.track_codec import tracklet_row
from modules.recording import Capture, CaptureCallback, LineSample, Picture, SourceFrame, TrackHeader
from modules.utils import Rect, Verdict

LENS: list[list[float]] = [[538.0, 0.0, 3.0], [0.0, 538.0, 2.0], [0.0, 0.0, 1.0]]
CODEC: CameraTrackCodec = CameraTrackCodec(depth=True)
TRACKLET_CODEC: TrackletTrackCodec = TrackletTrackCodec(players=False)
COLOR_INFO: dict[str, Any] = {'width': 6, 'height': 4, 'intrinsics': LENS, 'mirror': False, 'straightened': False}


class FakePlayer:
    """A player as a replay sees it: the tests hand its captures and its jumps, and set its verdict."""
    def __init__(self) -> None:
        self.callbacks: list[CaptureCallback] = []
        self.jump_callbacks: list[Callable[[], None]] = []
        self.faults: dict[str, str] = {}

    def add_capture_callback(self, callback: CaptureCallback) -> None:
        self.callbacks.append(callback)

    def add_jump_callback(self, callback: Callable[[], None]) -> None:
        self.jump_callbacks.append(callback)

    def set_fault(self, name: str, reason: str) -> None:
        if reason:
            self.faults[name] = reason
        else:
            self.faults.pop(name, None)

    def jump(self) -> None:
        for callback in self.jump_callbacks:
            callback()

    def hand(self, capture: Capture) -> None:
        for callback in self.callbacks:
            callback(capture)


def capture(timestamp: float, cam_id: int = 1, color: float | None | bool = None, depth: float | None | bool = False,
            imu: tuple[float, float] | None = None, tracklets: float | None | bool = False,
            info: dict[str, Any] | None = None, camera: bool = True) -> Capture:
    """A capture at `timestamp` on the play's clock: its color with that latency (False: it never came), its depth and
    confidence with theirs, its tilt and roll with the color's, its tracklets with theirs; `info`: the color's, None for a
    clip of before; `camera`: whether it holds the camera track."""
    pictures: dict[str, Picture] = {}
    latencies: dict[str, float | None] = {}
    lines: dict[str, LineSample] = {}
    if color is not False:
        pictures[COLOR_TRACK] = Picture(np.zeros((4, 6, 3), np.uint8))
        latencies[COLOR_TRACK] = color if not isinstance(color, bool) else None
        if camera:
            lines[CAMERA_TRACK] = LineSample(10.0, latencies[COLOR_TRACK], [camera_row(ImuReading(*imu) if imu else None, None)])
    if depth is not False:
        pictures[DEPTH_TRACK] = Picture(np.full((4, 6), 500, np.uint16))
        pictures[CONFIDENCE_TRACK] = Picture(np.full((4, 6), 200, np.uint8))
        latencies[DEPTH_TRACK] = latencies[CONFIDENCE_TRACK] = depth if not isinstance(depth, bool) else None
    if tracklets is not False:
        tracklet = CameraTracklet(cam_id=cam_id, id=5, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=9, timestamp=10.0)
        lines[TRACKLETS_TRACK] = LineSample(10.0, tracklets if not isinstance(tracklets, bool) else None, [tracklet_row(tracklet)])
    headers: dict[str, TrackHeader] = {h.name: h for h in (*CODEC.headers, *TRACKLET_CODEC.headers)}
    if info is not None:
        headers[COLOR_TRACK] = headers[COLOR_TRACK].with_info(info)
        headers[DEPTH_TRACK] = headers[DEPTH_TRACK].with_info({'alignment': None, 'step': 3})
    else:
        headers = {}
    return Capture(cam_id, timestamp, SourceFrame(0, 0), pictures, latencies, lines, headers)


def wait_for(condition: Callable[[], bool], seconds: float = 2.0) -> bool:
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.002)
    return condition()


class ReplayCameraTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = replay.ReplayCameraSettings()
        self.settings.initialize()
        self.player = FakePlayer()
        self.camera = replay.Camera(self.player, CODEC, TRACKLET_CODEC, self.settings, self.settings.sensor,
                                    self.settings.imu, self.settings.sensor, cam_id=1)
        self.frames: list[tuple[float, CameraFrame]] = []
        self.tracklets: list[tuple[float, CameraTracklets]] = []
        self.camera.add_frame_callback(lambda frame: self.frames.append((time.perf_counter(), frame)))
        self.camera.add_tracklet_callback(lambda message: self.tracklets.append((time.perf_counter(), message)))
        self.camera.start()
        self.addCleanup(self.camera.join, 1.0)
        self.addCleanup(self.camera.stop)

    def come(self, count: int) -> None:
        """Waits for `count` frames, which go out on the frames' replay thread."""
        self.assertTrue(wait_for(lambda: len(self.frames) >= count), len(self.frames))

    def test_a_capture_of_this_camera_is_stamped_and_handed_over(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, cam_id=0, info=COLOR_INFO))      # another camera's
        self.player.hand(capture(now, info=COLOR_INFO))
        self.come(1)
        time.sleep(0.02)
        [(_, frame)] = self.frames
        self.assertEqual((frame.cam_id, frame.kind, frame.timestamp), (1, FrameType.VIDEO, now))
        assert frame.arrival is not None
        self.assertGreaterEqual(frame.arrival, now)
        self.assertTrue(self.camera.connected)

    def test_it_runs_from_its_start_to_its_stop(self) -> None:
        self.assertTrue(self.settings.running)
        self.camera.stop()
        self.assertFalse(self.settings.running)
        self.assertFalse(self.camera.connected)

    def test_stopped_it_emits_nothing(self) -> None:
        self.camera.stop()
        self.player.hand(capture(time.perf_counter(), info=COLOR_INFO))
        time.sleep(0.05)
        self.assertEqual(self.frames, [])

    def test_the_color_goes_out_its_recorded_latency_after_its_capture_and_the_depth_its_own(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, color=0.04, depth=0.08, info=COLOR_INFO))
        self.come(2)
        (color_at, color), (depth_at, depth) = self.frames
        self.assertEqual([color.kind, depth.kind], [FrameType.VIDEO, FrameType.DEPTH])
        self.assertEqual((color.timestamp, depth.timestamp), (now, now))
        self.assertGreaterEqual(color_at, now + 0.04)
        self.assertLess(color_at, now + 0.07)
        self.assertGreaterEqual(depth_at, now + 0.08)
        self.assertEqual(int(depth.image[0, 0]), 1500)        # 500 codes of 3 mm
        assert depth.confidence is not None
        self.assertEqual(int(depth.confidence[0, 0]), 200)

    def test_a_depth_without_a_recorded_latency_goes_right_behind_its_color(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, color=0.05, depth=None, info=COLOR_INFO))
        self.come(2)
        self.assertEqual([frame.kind for _, frame in self.frames], [FrameType.VIDEO, FrameType.DEPTH])
        self.assertGreaterEqual(self.frames[1][0], now + 0.05)

    def test_frames_go_out_in_capture_order_where_a_later_one_s_latency_is_the_shorter(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, color=0.08, info=COLOR_INFO))
        self.player.hand(capture(now + 0.01, color=0.0, info=COLOR_INFO))
        self.player.hand(capture(now + 0.02, color=None, info=COLOR_INFO))     # without a recorded latency: after them
        self.come(3)
        np.testing.assert_allclose([frame.timestamp - now for _, frame in self.frames], [0.0, 0.01, 0.02], atol=1e-6)
        self.assertGreaterEqual(self.frames[1][0], now + 0.08)

    def test_a_frame_not_straightened_gets_its_reprojection_and_the_tilt_follows(self) -> None:
        self.camera.rotation = 90                                   # the app's turn, without a tilt correction
        self.player.hand(capture(time.perf_counter(), color=0.05, imu=(12.0, 1.0), info=COLOR_INFO))
        self.assertNotEqual(self.settings.imu.tilt_measured, 12.0)
        self.come(1)
        frame = self.frames[0][1]
        self.assertFalse(frame.straightened)
        self.assertIsNotNone(frame.reprojection)
        self.assertEqual(self.settings.imu.tilt_measured, 12.0)

    def test_a_clip_of_before_plays_straight_without_a_reprojection(self) -> None:
        self.player.hand(capture(time.perf_counter(), info=None))
        self.come(1)
        frame = self.frames[0][1]
        self.assertEqual((frame.reprojection, frame.mirror, frame.straightened), (None, False, True))

    def test_the_video_and_the_depth_are_counted_as_they_go_out(self) -> None:
        assert self.camera.depth is not None
        now: float = time.perf_counter()
        with patch.object(self.camera.video, 'add') as video, patch.object(self.camera.depth, 'add') as depth:
            for i in range(3):
                self.player.hand(capture(now + i * 0.02, depth=None, info=COLOR_INFO))
            self.come(6)
        self.assertEqual([c.args[1] for c in video.call_args_list], [now, now + 0.02, now + 0.04])
        self.assertEqual(depth.call_count, 3)

    def test_a_recording_without_the_camera_track_plays_without_a_reading_and_stays_green(self) -> None:
        for info in (COLOR_INFO, None):                 # version 2, and a version 1 clip without headers
            with self.subTest(version=2 if info else 1):
                self.frames.clear()
                self.player.hand(capture(time.perf_counter(), tracklets=None, info=info, camera=False))
                self.come(1)
                [(_, frame)] = self.frames
                self.assertEqual((frame.imu, frame.sensor), (None, None))
                self.camera.update(time.perf_counter())
                self.assertLessEqual(self.camera.status().parts['imu'], Verdict.GREEN)
                self.assertEqual(self.player.faults, {})

    def test_a_recording_without_tracklets_sets_the_tracklets_replay_s_fault(self) -> None:
        self.player.hand(capture(time.perf_counter(), info=COLOR_INFO))
        self.come(1)
        self.assertEqual(list(self.player.faults.values()), ['camera 1 tracklets: none'])

    def test_a_jump_drops_the_frames_that_wait(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, color=5.0, info=COLOR_INFO))
        self.player.jump()
        self.player.hand(capture(now + 0.01, color=0.02, info=COLOR_INFO))
        self.come(1)
        time.sleep(0.05)
        self.assertEqual([frame.timestamp for _, frame in self.frames], [now + 0.01])
        self.assertLess(self.frames[0][0], now + 0.5)

    def test_a_capture_s_tracklets_come_after_their_latency_with_its_stamp_and_an_arrival(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, tracklets=0.03, info=COLOR_INFO))
        self.assertTrue(wait_for(lambda: self.tracklets))
        came, message = self.tracklets[0]
        self.assertGreaterEqual(came, now + 0.03)
        self.assertEqual((message.cam_id, message.timestamp, message.straightened), (1, now, True))
        self.assertEqual((message.tracklets[0].cam_id, message.tracklets[0].id, message.tracklets[0].timestamp), (1, 5, now))
        assert message.arrival is not None
        self.assertGreaterEqual(message.arrival, now + 0.03)

    def test_a_capture_none_came_for_sends_no_tracklets(self) -> None:
        self.player.hand(capture(time.perf_counter(), info=COLOR_INFO))
        self.come(1)
        time.sleep(0.03)
        self.assertEqual(self.tracklets, [])

    def test_a_jump_drops_the_tracklets_that_wait(self) -> None:
        now: float = time.perf_counter()
        self.player.hand(capture(now, color=False, tracklets=0.2, info=COLOR_INFO))
        self.player.jump()
        self.player.hand(capture(now + 0.01, color=False, tracklets=0.0, info=COLOR_INFO))
        self.assertTrue(wait_for(lambda: self.tracklets))
        time.sleep(0.25)
        self.assertEqual([message.timestamp for _, message in self.tracklets], [now + 0.01])


class NoTrackletsTest(unittest.TestCase):
    def test_a_camera_without_a_tracklet_codec_plays_its_frames_alone(self) -> None:
        settings = replay.ReplayCameraSettings()
        settings.initialize()
        player = FakePlayer()
        camera = replay.Camera(player, CODEC, None, settings, settings.sensor, settings.imu, cam_id=1)
        frames: list[CameraFrame] = []
        tracklets: list[CameraTracklets] = []
        camera.add_frame_callback(frames.append)
        camera.add_tracklet_callback(tracklets.append)
        camera.start()
        try:
            player.hand(capture(time.perf_counter(), tracklets=0.0, info=COLOR_INFO))
            self.assertTrue(wait_for(lambda: frames))
            time.sleep(0.03)
        finally:
            camera.stop()
            camera.join(1.0)
        self.assertEqual(tracklets, [])
        self.assertEqual(len(player.callbacks), 1)


if __name__ == '__main__':
    unittest.main()
