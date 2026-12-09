"""`RecordingJoin`: on its own thread, the submits return at once and its thread matches in the order the samples came;
through the recorder, a capture's completing tracks joined (color and depth), and the wait for the tracks that follow
it (tracklets, poses), settled by a later sample."""

import threading
import time
import unittest
from typing import Any

from modules.recording import RecorderSettings, TrackCodec
from modules.recording.recorder import RecState
from modules.recording.recording_join import KEPT, RecordedCapture, RecordingJoin
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, POSES, TRACKLETS, cam_frame, cam_tracklets, depth_frame, \
    headers, poses, recorder, tracklets, video_frame

FRAMES: int = 12           # under `KEPT`: one sender may run that far ahead of the other
INTERVAL: float = 0.02      # s between captures, 50 fps


def submit(join: RecordingJoin, codec: TrackCodec, item: Any) -> None:
    for sample in codec.samples(item):
        join.submit(sample)


class RecordingJoinThreadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.join = RecordingJoin(headers([CAMERA, TRACKLETS]))
        self.captures: list[RecordedCapture] = []
        self.threads: list[str] = []

        def on_capture(capture: RecordedCapture) -> None:
            self.captures.append(capture)
            self.threads.append(threading.current_thread().name)
        self.join.add_capture_callback(on_capture)
        self.join.start()

    def tearDown(self) -> None:
        self.join.stop()

    def test_samples_from_two_threads_match_on_the_join_thread_in_order(self) -> None:
        def frames() -> None:
            for i in range(FRAMES):
                submit(self.join, CAMERA, cam_frame(0, i, i * INTERVAL))

        def sent_tracklets() -> None:
            for i in range(FRAMES):
                submit(self.join, TRACKLETS, cam_tracklets(0, i * INTERVAL))
        senders = [threading.Thread(target=frames), threading.Thread(target=sent_tracklets)]
        for sender in senders:
            sender.start()
        for sender in senders:
            sender.join()
        self.join.settle()
        self.join.flush()

        self.assertEqual([c.timestamp for c in self.captures], [i * INTERVAL for i in range(FRAMES)])
        self.assertTrue(all('tracklets' in c.samples for c in self.captures))
        self.assertEqual(set(self.threads), {'RecordingJoin'})

    def test_a_submit_returns_before_its_capture_is_handed_on(self) -> None:
        handed: threading.Event = threading.Event()
        release: threading.Event = threading.Event()

        def slow(capture: RecordedCapture) -> None:
            handed.set()
            release.wait(2.0)
        self.join.add_capture_callback(slow)
        submit(self.join, CAMERA, cam_frame(0, 0, 0.0))
        submit(self.join, TRACKLETS, cam_tracklets(0, 0.0))
        self.assertTrue(handed.wait(2.0))
        start: float = time.perf_counter()
        submit(self.join, CAMERA, cam_frame(0, 1, INTERVAL))         # the join's thread is held in the callback
        self.assertLess(time.perf_counter() - start, 0.05)
        self.assertGreater(self.join.waiting, 0)
        release.set()
        self.join.settle()

    def test_flush_hands_on_what_waits_and_returns_after(self) -> None:
        submit(self.join, CAMERA, cam_frame(0, 0, 0.0))                # its tracklets never come
        self.join.flush()
        self.assertEqual(len(self.captures), 1)
        self.assertNotIn('tracklets', self.captures[0].samples)
        self.assertEqual(self.join.waiting, 0)

    def test_a_sample_of_tracks_the_join_does_not_hold_is_left_out(self) -> None:
        for sample in DEPTH_CAMERA.samples(depth_frame(1000, 0.0)):
            self.join.submit(sample)
        self.join.settle()
        self.assertEqual(self.join.waiting, 0)

    def test_one_sample_fills_its_tracks_and_is_counted_once(self) -> None:
        submit(self.join, CAMERA, cam_frame(0, 0, 0.0))
        self.join.flush()
        capture = self.captures[0]
        self.assertIs(capture.samples['color'], capture.samples['imu'])
        self.assertIs(capture.samples['color'], capture.samples['sensor'])
        self.assertEqual(len(capture.unique), 1)
        self.assertEqual(capture.nbytes, cam_frame(0, 0, 0.0).image.nbytes)


class RecordingJoinLifecycleTest(unittest.TestCase):
    def test_a_sample_before_start_is_an_error_and_one_after_stop_is_dropped(self) -> None:
        join = RecordingJoin(headers([CAMERA]))
        captures: list[RecordedCapture] = []
        join.add_capture_callback(captures.append)
        with self.assertRaises(RuntimeError):
            submit(join, CAMERA, cam_frame(0, 0, 0.0))
        join.start()
        join.stop()
        submit(join, CAMERA, cam_frame(0, 0, 0.0))
        join.flush()                                  # returns at once
        self.assertEqual(captures, [])

    def test_a_join_needs_a_track_that_completes_its_captures(self) -> None:
        with self.assertRaises(ValueError):
            RecordingJoin(headers([TRACKLETS]))


class RecorderTest(unittest.TestCase):
    """The join as the recorder runs it, its matching on the test's thread."""
    CODECS: list[TrackCodec] = [DEPTH_CAMERA]

    def setUp(self) -> None:
        self.recorder = recorder(self.CODECS)
        self.recorder.state = RecState.REC

    def tearDown(self) -> None:
        self.recorder.settings.unbind(RecorderSettings.start, self.recorder._on_start)

    def take(self, count: int) -> list[RecordedCapture]:
        return [self.recorder.frames[0].get_nowait() for _ in range(count)]

    def submit_capture(self, i: int) -> None:
        """Frame `i`'s color and depth."""
        self.recorder.submit(DEPTH_CAMERA, video_frame(i))
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, float(i)))


class PairingTest(RecorderTest):
    def test_a_depth_frame_takes_the_color_frame_captured_with_it(self) -> None:
        self.submit_capture(0)
        for i in (1, 2):
            self.recorder.submit(DEPTH_CAMERA, video_frame(i))         # color arrives first
        self.recorder.submit(DEPTH_CAMERA, depth_frame(2000, 1.0))      # the camera stamps one capture alike
        _, capture = self.take(2)
        self.assertEqual(capture.timestamp, 1.0)
        self.assertEqual(int(capture.samples['depth'].item.image[0, 0]), 2000)
        self.assertIs(capture.samples['depth'], capture.samples['confidence'])
        self.assertTrue(self.recorder.frames[0].empty())

    def test_a_capture_before_the_first_depth_is_not_recorded(self) -> None:
        for i in range(3):
            self.recorder.submit(DEPTH_CAMERA, video_frame(i))
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 1.0))
        self.assertEqual([c.timestamp for c in self.take(1)], [1.0])

    def test_a_color_frame_whose_depth_never_comes_goes_without_it(self) -> None:
        for i in range(3):
            self.recorder.submit(DEPTH_CAMERA, video_frame(i))
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 0.0))     # the first capture
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 2.0))     # frame 1's depth was dropped upstream
        captures = self.take(3)
        self.assertEqual([c.timestamp for c in captures], [0.0, 1.0, 2.0])
        self.assertEqual(sorted(captures[1].samples), ['color', 'imu', 'sensor'])

    def test_a_color_frame_past_kept_goes_without_its_depth(self) -> None:
        self.submit_capture(0)                                          # the first capture
        for i in range(1, KEPT + 2):
            self.recorder.submit(DEPTH_CAMERA, video_frame(i))          # no depth comes for any of them
        captures = self.take(2)
        self.assertEqual((captures[1].timestamp, 'depth' in captures[1].samples), (1.0, False))

    def test_a_depth_whose_color_frame_never_comes_is_not_written(self) -> None:
        self.submit_capture(0)
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 1.0))      # frame 1 was lost upstream
        self.submit_capture(2)
        self.assertEqual([c.timestamp for c in self.take(2)], [0.0, 2.0])
        self.assertTrue(self.recorder.frames[0].empty())

    def test_a_color_frame_captured_after_the_depth_waits_for_its_own(self) -> None:
        self.recorder.submit(DEPTH_CAMERA, video_frame(5))
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 4.0))      # no color frame of its own
        self.assertTrue(self.recorder.frames[0].empty())
        self.recorder.submit(DEPTH_CAMERA, depth_frame(2000, 5.0))
        [capture] = self.take(1)
        self.assertEqual((capture.timestamp, int(capture.samples['depth'].item.image[0, 0])), (5.0, 2000))

    def test_nothing_is_recorded_before_the_first_depth(self) -> None:
        self.recorder.submit(DEPTH_CAMERA, video_frame(0))
        self.assertTrue(self.recorder.frames[0].empty())

    def test_the_frames_are_kept_as_delivered(self) -> None:
        frame = video_frame(0)
        self.recorder.submit(DEPTH_CAMERA, frame)
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 0.0))
        self.assertIs(self.take(1)[0].samples['color'].item, frame)

    def test_a_capture_before_the_first_depth_is_not_counted(self) -> None:
        for i in range(3):
            self.recorder.submit(DEPTH_CAMERA, video_frame(i))
        self.recorder.submit(DEPTH_CAMERA, depth_frame(1000, 2.0))     # a late start, within `KEPT`
        self.assertEqual(self.recorder._missing_warnings['depth'].total, 0)

    def test_a_depth_that_stops_is_silent_and_its_captures_go_without_it(self) -> None:
        self.submit_capture(0)
        for i in range(1, KEPT + 3):
            self.recorder.submit(DEPTH_CAMERA, video_frame(i))          # no depth comes any more
        captures = self.take(KEPT + 3)
        self.assertEqual([c.timestamp for c in captures], [float(i) for i in range(KEPT + 3)])
        self.assertFalse(any('depth' in c.samples for c in captures[1:]))
        self.assertEqual(self.recorder._missing_warnings['depth'].total, KEPT + 2)
        self.assertEqual(self.recorder._missing_warnings['confidence'].total, KEPT + 2)

    def test_a_depth_that_never_sends_records_nothing_counted_and_named(self) -> None:
        with self.assertLogs('modules.recording.recorder', 'WARNING') as logs:
            for i in range(KEPT + 3):
                self.recorder.submit(DEPTH_CAMERA, video_frame(i))      # a depth declared, none ever sent
        self.assertTrue(self.recorder.frames[0].empty())                # no capture is written
        self.assertEqual(self.recorder.recording_join.waiting, 0)       # nor held
        self.assertEqual(self.recorder._missing_warnings['depth'].total, KEPT + 3)
        self.assertEqual(sorted(logs.output),
                         ['WARNING:modules.recording.recorder:Recorder: camera 0 sends no confidence, recording without it',
                          'WARNING:modules.recording.recorder:Recorder: camera 0 sends no depth, recording without it'])

    def test_a_completing_sample_is_let_go_while_the_recorder_does_not_record(self) -> None:
        self.recorder.state = RecState.IDLE
        self.submit_capture(0)
        self.assertEqual(self.recorder.recording_join.waiting, 0)
        self.assertTrue(self.recorder.frames[0].empty())


class FollowingTest(RecorderTest):
    """The tracklets and the poses follow the capture."""
    CODECS: list[TrackCodec] = [DEPTH_CAMERA, TRACKLETS, POSES]

    def submit_tracklets(self, timestamp: float) -> None:
        self.recorder.submit(TRACKLETS, tracklets(timestamp))

    def submit_poses(self, timestamp: float, nobody: bool = False) -> None:
        """The pose set of camera 0's image captured at `timestamp`."""
        self.recorder.submit(POSES, ({} if nobody else poses(timestamp), {0: timestamp}))

    def settle(self, timestamp: float) -> None:
        """The tracklets and poses of the capture at `timestamp`."""
        self.submit_tracklets(timestamp)
        self.submit_poses(timestamp)

    def test_a_capture_waits_for_each_track_that_follows_it(self) -> None:
        self.submit_capture(0)
        self.submit_tracklets(0.0)
        self.assertTrue(self.recorder.frames[0].empty())                # its poses are on their way
        self.submit_poses(0.0)
        [capture] = self.take(1)
        self.assertEqual(sorted(capture.samples), ['color', 'confidence', 'depth', 'imu', 'poses', 'sensor', 'tracklets'])

    def test_a_newer_capture_does_not_end_the_wait_and_the_order_holds(self) -> None:
        self.submit_capture(0)
        self.settle(0.0)
        for i in (1, 2):
            self.submit_capture(i)
        self.assertEqual(self.recorder.frames[0].qsize(), 1)            # captures 1 and 2 wait, however long
        for i in (1, 2):
            self.settle(float(i))
        self.assertEqual([c.timestamp for c in self.take(3)], [0.0, 1.0, 2.0])

    def test_a_later_sample_settles_a_capture_without_its_own(self) -> None:
        self.submit_capture(0)
        self.settle(0.0)
        self.submit_capture(1)
        self.submit_capture(2)
        self.settle(2.0)                                                # capture 1's never came
        captures = self.take(3)
        self.assertEqual([sorted(set(c.samples) & {'tracklets', 'poses'}) for c in captures],
                         [['poses', 'tracklets'], [], ['poses', 'tracklets']])

    def test_a_track_that_never_sends_is_silent_after_kept_captures(self) -> None:
        for i in range(KEPT - 1):
            self.submit_capture(i)
            self.submit_poses(float(i))                                 # no tracklets ever come
        self.assertTrue(self.recorder.frames[0].empty())                # they wait for the tracklets
        with self.assertLogs('modules.recording.recorder', 'WARNING') as logs:
            for i in range(KEPT - 1, KEPT + 3):
                self.submit_capture(i)
                self.submit_poses(float(i))
        self.assertEqual(self.recorder.recording_join.waiting, 0)       # silent: nothing waits for it
        captures = self.take(KEPT + 3)
        self.assertFalse(any('tracklets' in c.samples for c in captures))
        self.assertEqual(self.recorder._missing_warnings['tracklets'].total, KEPT + 3)
        self.assertEqual(self.recorder._missing_warnings['poses'].total, 0)
        self.assertEqual(logs.output, ['WARNING:modules.recording.recorder:Recorder: camera 0 sends no tracklets, recording without it'])

    def test_a_silent_track_that_sends_again_is_waited_for_again(self) -> None:
        for i in range(KEPT):
            self.submit_capture(i)
            self.submit_poses(float(i))                                 # the tracklets are silent
        self.take(KEPT)
        with self.assertLogs('modules.recording.recorder', 'INFO') as logs:
            self.submit_tracklets(float(KEPT))
        self.assertIn('INFO:modules.recording.recorder:Recorder: camera 0 sends tracklets again', logs.output)
        self.submit_capture(KEPT)
        self.submit_poses(float(KEPT))
        self.submit_capture(KEPT + 1)
        self.submit_poses(float(KEPT + 1))
        [capture] = self.take(1)                                        # capture KEPT had its tracklets
        self.assertIn('tracklets', capture.samples)
        self.assertTrue(self.recorder.frames[0].empty())                # capture KEPT + 1 waits for its own

    def test_the_panel_names_the_silent_tracks(self) -> None:
        with self.assertLogs('modules.recording.recorder', 'INFO'):
            for i in range(KEPT):
                self.submit_capture(i)                                  # neither tracklets nor poses come
            self.recorder._update_counts()
            self.assertEqual(self.recorder.settings.silent_tracks, '0: poses, tracklets')
            self.submit_tracklets(float(KEPT))
            self.recorder._update_counts()
            self.assertEqual(self.recorder.settings.silent_tracks, '0: poses')
            self.submit_poses(float(KEPT))
            self.recorder._update_counts()
        self.assertEqual(self.recorder.settings.silent_tracks, '')

    def test_a_set_that_came_empty_goes_with_its_capture(self) -> None:
        self.submit_capture(0)
        self.submit_tracklets(0.0)
        self.submit_poses(0.0, nobody=True)
        [capture] = self.take(1)
        self.assertEqual(capture.samples['poses'].item, (0, {}))

    def test_a_set_without_the_camera_does_not_settle_its_captures(self) -> None:
        self.submit_capture(0)
        self.submit_tracklets(0.0)
        self.recorder.submit(POSES, ({}, {1: 5.0}))
        self.assertTrue(self.recorder.frames[0].empty())

    def test_a_following_sample_goes_in_while_the_recording_stops(self) -> None:
        self.submit_capture(0)
        self.recorder.state = RecState.STOP
        self.settle(0.0)
        self.assertEqual(len(self.take(1)), 1)

    def test_a_waiting_capture_keeps_its_tracklets_past_kept_newer_ones(self) -> None:
        self.submit_tracklets(0.0)
        self.submit_capture(0)                                          # waits for its poses
        for i in range(1, KEPT + 2):
            self.submit_tracklets(float(i))                             # its own tracklets pushed out of the stream
        self.submit_poses(0.0)
        [capture] = self.take(1)
        self.assertEqual(capture.samples['tracklets'].timestamp, 0.0)

    def test_the_end_writes_what_waits(self) -> None:
        self.submit_capture(0)
        self.submit_capture(1)
        self.recorder.recording_join.flush()
        self.assertEqual(self.recorder.frames[0].qsize(), 2)


if __name__ == '__main__':
    unittest.main()
