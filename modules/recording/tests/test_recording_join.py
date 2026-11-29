"""`RecordingJoin`: on its own thread, the submits return at once and its thread matches in the order the items came;
through the recorder, a capture's color and depth paired, and the wait for its tracklets and the poses asked for,
settled by the streams' order."""

import threading
import time
import unittest
from dataclasses import replace

from modules.camera import CameraFrame, FrameType
from modules.recording import RecorderSettings, Track
from modules.recording.recorder import RecState
from modules.recording.recording_join import KEPT, RecordedCapture, RecordingJoin
from modules.recording.tests.recordings import LENS, cam_frame, cam_tracklets, video_frame, poses, tracklets, depth_frame, recorder

FRAMES: int = 12           # under `KEPT`: one sender may run that far ahead of the other
INTERVAL: float = 0.02      # s between captures, 50 fps


class RecordingJoinThreadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.join = RecordingJoin(with_depth=False)
        self.captures: list[RecordedCapture] = []
        self.threads: list[str] = []

        def on_capture(capture: RecordedCapture) -> None:
            self.captures.append(capture)
            self.threads.append(threading.current_thread().name)
        self.join.add_capture_callback(on_capture)
        self.join.expect_tracks(0, tracklets=True, poses=False)
        self.join.start()

    def tearDown(self) -> None:
        self.join.stop()

    def test_items_from_two_threads_match_on_the_join_thread_in_order(self) -> None:
        def frames() -> None:
            for i in range(FRAMES):
                self.join.submit_frame(cam_frame(0, i, i * INTERVAL))

        def tracklets() -> None:
            for i in range(FRAMES):
                self.join.submit_tracklets(cam_tracklets(0, i * INTERVAL))
        senders = [threading.Thread(target=frames), threading.Thread(target=tracklets)]
        for sender in senders:
            sender.start()
        for sender in senders:
            sender.join()
        self.join.settle()
        self.join.flush()

        self.assertEqual([c.video.timestamp for c in self.captures], [i * INTERVAL for i in range(FRAMES)])
        self.assertTrue(all(c.tracklets is not None for c in self.captures))
        self.assertEqual(set(self.threads), {'RecordingJoin'})

    def test_a_submit_returns_before_its_capture_is_handed_on(self) -> None:
        handed: threading.Event = threading.Event()
        release: threading.Event = threading.Event()

        def slow(capture: RecordedCapture) -> None:
            handed.set()
            release.wait(2.0)
        self.join.add_capture_callback(slow)
        self.join.submit_frame(cam_frame(0, 0, 0.0))
        self.join.submit_tracklets(cam_tracklets(0, 0.0))
        self.assertTrue(handed.wait(2.0))
        start: float = time.perf_counter()
        self.join.submit_frame(cam_frame(0, 1, INTERVAL))         # the join's thread is held in the callback
        self.assertLess(time.perf_counter() - start, 0.05)
        self.assertGreater(self.join.waiting, 0)
        release.set()
        self.join.settle()

    def test_flush_hands_on_what_waits_and_returns_after(self) -> None:
        self.join.submit_frame(cam_frame(0, 0, 0.0))                # its tracklets never come
        self.join.flush()
        self.assertEqual(len(self.captures), 1)
        self.assertIsNone(self.captures[0].tracklets)
        self.assertEqual(self.join.waiting, 0)

    def test_depth_is_left_out_when_not_recorded(self) -> None:
        frame = cam_frame(0, 0, 0.0)
        depth = type(frame)(0, FrameType.DEPTH, frame.image[..., 0].astype('uint16'), 0.0)
        self.join.submit_frame(depth)
        self.join.settle()
        self.assertEqual(self.join.waiting, 0)


class RecordingJoinLifecycleTest(unittest.TestCase):
    def test_an_item_before_start_is_an_error_and_one_after_stop_is_dropped(self) -> None:
        join = RecordingJoin(with_depth=False)
        captures: list[RecordedCapture] = []
        join.add_capture_callback(captures.append)
        with self.assertRaises(RuntimeError):
            join.submit_frame(cam_frame(0, 0, 0.0))
        join.start()
        join.stop()
        join.submit_frame(cam_frame(0, 0, 0.0))
        join.flush()                                  # returns at once
        self.assertEqual(captures, [])


class PairingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.recorder = recorder([Track.VIDEO, Track.DEPTH])
        self.recorder.state = RecState.REC

    def tearDown(self) -> None:
        self.recorder.settings.unbind(RecorderSettings.start, self.recorder._on_start)

    def test_a_depth_frame_takes_the_color_frame_captured_with_it(self) -> None:
        for i in range(3):
            self.recorder.submit_frame(video_frame(i))         # color arrives first
        self.recorder.submit_frame(depth_frame(1000, 1.0))      # the camera stamps one capture alike
        capture = self.recorder.frames[0].get_nowait()
        self.assertEqual(capture.video.timestamp, 1.0)
        assert capture.depth is not None
        self.assertEqual(int(capture.depth.image[0, 0]), 1000)
        self.assertTrue(self.recorder.frames[0].empty())

    def test_a_color_frame_whose_depth_never_comes_is_written_with_an_empty_depth(self) -> None:
        for i in range(3):
            self.recorder.submit_frame(video_frame(i))
        self.recorder.submit_frame(depth_frame(1000, 0.0, confidence=200))     # the first capture
        self.recorder.submit_frame(depth_frame(1000, 2.0, confidence=200))     # frame 1's depth was dropped upstream
        captures = [self.recorder.frames[0].get_nowait() for _ in range(3)]
        self.assertEqual([c.video.timestamp for c in captures], [0.0, 1.0, 2.0])
        empty = captures[1].depth
        assert empty is not None and empty.confidence is not None
        self.assertEqual((empty.timestamp, int(empty.image.max()), int(empty.confidence.max()), empty.image.shape),
                         (1.0, 0, 0, (300, 374)))

    def test_an_empty_depth_has_a_confidence_of_0_though_the_last_depth_had_none(self) -> None:
        self.recorder.submit_frame(video_frame(0))
        with self.assertLogs('modules.recording.recorder', 'ERROR'):
            self.recorder.submit_frame(replace(depth_frame(1000, 0.0), confidence=None))    # dropped with its capture
        self.recorder.submit_frame(video_frame(1))
        self.recorder.submit_frame(video_frame(2))
        self.recorder.submit_frame(depth_frame(1000, 2.0))
        empty = self.recorder.frames[0].get_nowait()
        assert empty.depth is not None and empty.depth.confidence is not None
        self.assertEqual((empty.video.timestamp, int(empty.depth.confidence.max())), (1.0, 0))

    def test_a_color_frame_past_kept_is_written_with_an_empty_depth(self) -> None:
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))      # the first capture
        for i in range(1, KEPT + 2):
            self.recorder.submit_frame(video_frame(i))          # no depth comes for any of them
        captures = [self.recorder.frames[0].get_nowait() for _ in range(2)]
        assert captures[1].depth is not None
        self.assertEqual((captures[1].video.timestamp, int(captures[1].depth.image.max())), (1.0, 0))

    def test_a_depth_whose_color_frame_never_comes_is_not_written(self) -> None:
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.recorder.submit_frame(depth_frame(1000, 1.0))      # frame 1 was lost upstream
        self.recorder.submit_frame(video_frame(2))
        self.recorder.submit_frame(depth_frame(1000, 2.0))
        self.assertEqual([self.recorder.frames[0].get_nowait().video.timestamp for _ in range(2)], [0.0, 2.0])
        self.assertTrue(self.recorder.frames[0].empty())

    def test_a_color_frame_captured_after_the_depth_waits_for_its_own(self) -> None:
        self.recorder.submit_frame(video_frame(5))
        self.recorder.submit_frame(depth_frame(1000, 4.0))      # no color frame of its own
        self.assertTrue(self.recorder.frames[0].empty())
        self.recorder.submit_frame(depth_frame(2000, 5.0))
        capture = self.recorder.frames[0].get_nowait()
        assert capture.depth is not None
        self.assertEqual((capture.video.timestamp, int(capture.depth.image[0, 0])), (5.0, 2000))

    def test_nothing_is_recorded_before_the_first_depth(self) -> None:
        self.recorder.submit_frame(video_frame(0))
        self.assertTrue(self.recorder.frames[0].empty())

    def test_the_frames_are_kept_as_delivered(self) -> None:
        frame = video_frame(0)
        mirrored = CameraFrame(0, FrameType.VIDEO, frame.image, 0.0, mirror=True, intrinsics=LENS)
        self.recorder.submit_frame(mirrored)
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertIs(self.recorder.frames[0].get_nowait().video.image, frame.image)


class TrackletTest(unittest.TestCase):
    def setUp(self) -> None:
        self.recorder = recorder([Track.VIDEO, Track.DEPTH])
        self.recorder.state = RecState.REC

    def tearDown(self) -> None:
        self.recorder.settings.unbind(RecorderSettings.start, self.recorder._on_start)

    def test_a_capture_waits_for_its_tracklets(self) -> None:
        self.recorder.submit_tracklets(tracklets(0.0))          # this camera sends tracklets
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.recorder.submit_frame(video_frame(1))
        self.recorder.submit_frame(depth_frame(1000, 1.0))      # its tracklets are on their way
        self.assertEqual(self.recorder.frames[0].qsize(), 1)
        self.recorder.submit_tracklets(tracklets(1.0))
        captures = [self.recorder.frames[0].get_nowait() for _ in range(2)]
        self.assertEqual([c.tracklets.timestamp if c.tracklets else None for c in captures], [0.0, 1.0])

    def test_a_newer_capture_does_not_end_the_wait_and_the_order_holds(self) -> None:
        self.recorder.submit_tracklets(tracklets(0.0))
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        for i in (1, 2):
            self.recorder.submit_frame(video_frame(i))
            self.recorder.submit_frame(depth_frame(1000, float(i)))
        self.assertEqual(self.recorder.frames[0].qsize(), 1)    # frames 1 and 2 wait, however long
        self.recorder.submit_tracklets(tracklets(1.0))
        self.recorder.submit_tracklets(tracklets(2.0))
        self.assertEqual([self.recorder.frames[0].get_nowait().video.timestamp for _ in range(3)], [0.0, 1.0, 2.0])

    def test_a_later_frame_s_tracklets_settle_a_frame_without_its_own(self) -> None:
        self.recorder.submit_tracklets(tracklets(0.0))
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.recorder.submit_frame(video_frame(1))
        self.recorder.submit_frame(depth_frame(1000, 1.0))
        self.recorder.submit_tracklets(tracklets(2.0))          # frame 1's never came
        captures = [self.recorder.frames[0].get_nowait() for _ in range(2)]
        self.assertIsNone(captures[1].tracklets)

    def test_a_stream_that_stopped_holds_no_more_than_kept(self) -> None:
        self.recorder.submit_tracklets(tracklets(0.0))
        for i in range(KEPT + 3):
            self.recorder.submit_frame(video_frame(i))
            self.recorder.submit_frame(depth_frame(1000, float(i)))
        self.assertEqual(self.recorder.recording_join.waiting, KEPT)

    def test_a_camera_said_to_send_tracklets_has_its_first_frame_wait_for_them(self) -> None:
        self.recorder.expect_tracks(0, tracklets=True, poses=False)
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))      # no tracklet has come yet: it waits
        self.assertTrue(self.recorder.frames[0].empty())
        self.recorder.submit_tracklets(tracklets(0.0))
        capture = self.recorder.frames[0].get_nowait()
        assert capture.tracklets is not None
        self.assertEqual(capture.tracklets.timestamp, 0.0)

    def test_what_a_camera_is_said_to_send_holds_across_recordings(self) -> None:
        self.recorder.expect_tracks(0, tracklets=True, poses=False)
        self.recorder.recording_join.reset()
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertTrue(self.recorder.frames[0].empty())

    def test_a_camera_without_tracklets_is_not_waited_for(self) -> None:
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertIsNone(self.recorder.frames[0].get_nowait().tracklets)

    def test_a_capture_waits_for_the_poses_asked_for(self) -> None:
        self.recorder.expect_poses(0, 0.0, True, True)
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertTrue(self.recorder.frames[0].empty())
        self.recorder.submit_poses(poses(0.0), 0.05)
        capture = self.recorder.frames[0].get_nowait()
        assert capture.poses is not None
        self.assertEqual(list(capture.poses.poses), [3])

    def test_a_frame_nobody_asked_poses_for_does_not_wait(self) -> None:
        self.recorder.expect_poses(0, 0.0, False, False)
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertIsNone(self.recorder.frames[0].get_nowait().poses)

    def test_a_capture_cut_with_nobody_in_it_is_asked_and_does_not_wait(self) -> None:
        self.recorder.expect_poses(0, 0.0, True, False)
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        capture = self.recorder.frames[0].get_nowait()
        self.assertEqual((capture.asked, capture.poses), (True, None))

    def test_a_frame_not_yet_said_waits_to_know(self) -> None:
        self.recorder.expect_poses(0, 0.0, False, False)               # this app says per frame
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.recorder.submit_frame(video_frame(1))
        self.recorder.submit_frame(depth_frame(1000, 1.0))      # not said yet for frame 1
        self.assertEqual(self.recorder.frames[0].qsize(), 1)
        self.recorder.expect_poses(0, 1.0, False, False)
        self.assertEqual(self.recorder.frames[0].qsize(), 2)

    def test_poses_asked_for_and_passed_by_a_later_frame_s_go_without(self) -> None:
        self.recorder.expect_poses(0, 0.0, True, True)
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertTrue(self.recorder.frames[0].empty())
        self.recorder.submit_poses(poses(1.0), 1.05)                  # the batch of frame 0 was dropped
        self.assertIsNone(self.recorder.frames[0].get_nowait().poses)

    def test_a_later_frame_s_word_settles_a_frame_none_was_said_of(self) -> None:
        self.recorder.expect_poses(0, 0.0, False, False)
        self.recorder.submit_frame(video_frame(1))
        self.recorder.submit_frame(depth_frame(1000, 1.0))      # no word of frame 1: its image was dropped
        self.assertTrue(self.recorder.frames[0].empty())
        self.recorder.expect_poses(0, 2.0, False, False)
        self.assertIsNone(self.recorder.frames[0].get_nowait().poses)

    def test_a_waiting_capture_keeps_its_tracklets_past_kept_newer_ones(self) -> None:
        self.recorder.expect_poses(0, 0.0, True, True)
        self.recorder.submit_tracklets(tracklets(0.0))
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))      # waits for its poses
        for i in range(1, KEPT + 2):
            self.recorder.submit_tracklets(tracklets(float(i)))  # its own tracklets pushed out of the stream
        self.recorder.submit_poses(poses(0.0), 0.05)
        capture = self.recorder.frames[0].get_nowait()
        assert capture.tracklets is not None
        self.assertEqual(capture.tracklets.timestamp, 0.0)

    def test_a_frame_nobody_asked_poses_for_is_not_asked(self) -> None:
        self.recorder.expect_poses(0, 0.0, False, False)
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.assertFalse(self.recorder.frames[0].get_nowait().asked)

    def test_the_end_writes_what_waits(self) -> None:
        self.recorder.submit_tracklets(tracklets(0.0))
        self.recorder.submit_frame(video_frame(0))
        self.recorder.submit_frame(depth_frame(1000, 0.0))
        self.recorder.submit_frame(video_frame(1))
        self.recorder.submit_frame(depth_frame(1000, 1.0))
        self.recorder.recording_join.flush()
        self.assertEqual(self.recorder.frames[0].qsize(), 2)


if __name__ == '__main__':
    unittest.main()
