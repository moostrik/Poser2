"""`Recorder`: the bound on what waits for the encoders, the writers, a color-only recorder."""

import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import io
import json

import numpy as np

from modules import video
from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, FrameType, SourceFrame, TrackingStatus
from modules.recording import Track, RecorderSettings, ChunkSettings
from modules.recording.chunk import finish_unmerged
from modules.recording.recorder import RecState
from modules.recording.recording_join import FramePoses, RecordedCapture
from modules.recording.tests.recordings import LENS, depth_frame, video_frame, recorder
from modules.utils import Rect


class QueueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.recorder = recorder([Track.VIDEO])
        self.recorder.state = RecState.REC

    def tearDown(self) -> None:
        self.recorder.settings.unbind(RecorderSettings.start, self.recorder._on_start)

    def test_beyond_the_bound_a_capture_is_dropped_whole_and_counted(self) -> None:
        bound: int = 3 * video_frame(0).image.nbytes
        with patch('modules.recording.recorder.HELD', bound):
            for i in range(5):
                self.recorder.submit_frame(video_frame(i))
        self.assertEqual(self.recorder.frames[0].qsize(), 3)
        self.assertEqual([self.recorder.frames[0].get_nowait().video.timestamp for _ in range(3)], [0.0, 1.0, 2.0])
        self.recorder._update_counts()
        self.assertEqual(self.recorder._drop_warning.total, 2)

    def test_a_capture_whose_depth_has_no_confidence_is_dropped_whole_counted_and_logged_once(self) -> None:
        depth = depth_frame(1000, 0.0)
        with self.assertLogs('modules.recording.recorder', 'ERROR') as logs:
            for _ in range(2):
                self.recorder._on_capture(RecordedCapture(video_frame(0), replace(depth, confidence=None), None))
        self.recorder._on_capture(RecordedCapture(video_frame(1), depth, None))
        self.assertEqual(self.recorder.frames[0].qsize(), 1)
        self.assertEqual(self.recorder.frames[0].get_nowait().video.timestamp, 1.0)
        self.recorder._update_counts()
        self.assertEqual(self.recorder._drop_warning.total, 2)
        self.assertEqual(len(logs.output), 1)

    def test_a_capture_left_from_the_last_recording_is_not_in_the_next(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.recorder.temp_path = Path(folder) / 'temp'
            self.recorder.data_path = folder
            self.recorder.submit_frame(video_frame(0))          # came after the last write
            self.recorder._start_recording()
            try:
                self.assertTrue(self.recorder.frames[0].empty())
            finally:
                self.recorder.state = RecState.STOP
                self.recorder._stop_recording()

    def test_the_cleanup_of_a_crash_leaves_the_new_recording_alone(self) -> None:
        made = threading.Event()
        reset = self.recorder.recording_join.reset

        def held(*args, **kwargs) -> None:
            made.wait()
            finish_unmerged(*args, **kwargs)

        def after_the_cleanup() -> None:            # the folder is made, no file is open
            made.set()
            assert self.recorder._unmerged is not None
            self.recorder._unmerged.join()
            reset()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.recorder.temp_path = Path(folder) / 'temp'
            self.recorder.data_path = folder
            left = self.recorder.temp_path / 'left'
            left.mkdir(parents=True)
            with patch('modules.recording.recorder.finish_unmerged', held), \
                    patch.object(self.recorder.recording_join, 'reset', after_the_cleanup):
                self.recorder._start_recording()
            try:
                self.assertFalse(left.exists())
                assert self.recorder.folder_path is not None
                self.assertTrue(self.recorder.folder_path.is_dir())
            finally:
                self.recorder.state = RecState.STOP
                self.recorder._stop_recording()

    def test_a_start_that_fails_is_given_up_once(self) -> None:
        self.recorder.state = RecState.START
        self.recorder.settings.recording = True
        self.recorder._start_recording = lambda: (_ for _ in ()).throw(OSError('no disk'))  # pyright: ignore[reportAttributeAccessIssue]
        with self.assertLogs('modules.recording.recorder', 'ERROR'):
            self.recorder._begin()
        self.assertEqual(self.recorder.state, RecState.IDLE)
        self.assertFalse(self.recorder.settings.recording)


class SplitTimerTest(unittest.TestCase):
    """A recorder with chunks fires its own split every `split_seconds` of a recording, from its deadline."""

    def setUp(self) -> None:
        self.recorder = recorder([Track.VIDEO], chunks=True)
        self.recorder.state = RecState.REC
        assert self.recorder.chunk_settings is not None
        self.chunks: ChunkSettings = self.recorder.chunk_settings
        self.chunks.split_seconds = 1
        self.splits: list[bool] = []
        self.chunks.bind(ChunkSettings.split, self.splits.append)

    def tearDown(self) -> None:
        self.chunks.unbind(ChunkSettings.split, self.splits.append)

    def test_before_its_deadline_a_chunk_is_not_split(self) -> None:
        self.recorder._chunk_start = time.perf_counter()
        self.recorder._update_recording()
        self.assertEqual(self.splits, [])

    def test_at_its_deadline_the_recorder_splits_and_counts_the_next_chunk_from_it(self) -> None:
        start: float = time.perf_counter() - 1.5
        self.recorder._chunk_start = start
        self.recorder._update_recording()
        self.assertEqual(len(self.splits), 1)
        self.assertEqual(self.recorder._chunk_start, start + 1.0)
        self.recorder._update_recording()
        self.assertEqual(len(self.splits), 1)


class NoChunksTest(unittest.TestCase):
    """A recorder without chunks writes one chunk from start to stop: no timer splits it."""

    def test_a_recording_long_past_a_chunk_s_length_is_not_split(self) -> None:
        rec = recorder([Track.VIDEO])
        rec.state = RecState.REC
        rec._chunk_start = time.perf_counter() - 1000.0
        rec._update_recording()
        self.assertFalse(rec.split_requested.is_set())
        self.assertIsNone(rec._split_at)
        self.assertIsNone(rec.chunk_settings)


class WriterTest(unittest.TestCase):
    def test_a_dead_encoder_ends_the_writer_and_stop_returns(self) -> None:
        writer = video.StreamWriter(video.ClipCodec.H264, video.Hardware.CPU)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            with self.assertLogs('modules.video.stream.stream_writer', 'ERROR'):
                writer.start(str(Path(folder) / 'no_such_folder' / 'out.mp4'), 30.0)      # ffmpeg cannot open it
                deadline = time.perf_counter() + 10.0
                while not writer.failed and time.perf_counter() < deadline:
                    writer.submit_frame(np.zeros((48, 64, 3), np.uint8))
                    time.sleep(0.02)
            self.assertTrue(writer.failed)
            writer.stop()                                       # returns, the encoder gone
            self.assertFalse(writer.thread is not None and writer.thread.is_alive())

    def test_a_stop_right_after_the_start_ends_the_writer(self) -> None:
        writer = video.StreamWriter(video.ClipCodec.H264, video.Hardware.CPU)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            writer.start(str(Path(folder) / 'out.mp4'), 30.0)
            writer.stop()
            self.assertFalse(writer.thread is not None and writer.thread.is_alive())


class ColorOnlyTest(unittest.TestCase):
    def test_a_color_recorder_needs_no_depth(self) -> None:
        color = recorder([Track.VIDEO])
        color.state = RecState.REC
        color.submit_frame(video_frame(0))
        self.assertIsNone(color.frames[0].get_nowait().depth)
        self.assertFalse(color.with_depth)


class _Writer(video.StreamWriter):
    """A writer that keeps what it is handed."""
    def __init__(self) -> None:
        super().__init__(video.ClipCodec.H264, video.Hardware.CPU)
        self.images: list[np.ndarray] = []

    def submit_frame(self, image: np.ndarray, nv12: bool = False) -> None:
        self.images.append(image)


def _half_lit(mirror: bool) -> RecordedCapture:
    """A capture with its flag: its left half lit, one tracklet on the left."""
    image: np.ndarray = np.zeros((4, 8, 3), np.uint8)
    image[:, :4] = 255
    frame = CameraFrame(0, FrameType.VIDEO, image, 1.0, mirror=mirror, intrinsics=LENS, straightened=False)
    tracklet = CameraTracklet(cam_id=0, id=1, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=1, timestamp=1.0)
    return RecordedCapture(frame, None, CameraTracklets(0, 1.0, [tracklet], straightened=True))


class StraightTrackletsTest(unittest.TestCase):
    def test_tracklets_that_are_not_straight_are_an_error(self) -> None:
        rec = recorder([Track.VIDEO])
        rec.submit_tracklets(CameraTracklets(0, 1.0, [], straightened=True))
        with self.assertRaisesRegex(ValueError, 'straightened tracklets only'):
            rec.submit_tracklets(CameraTracklets(0, 1.0, [], straightened=False))


class DeliveredTest(unittest.TestCase):
    def test_a_frame_is_stored_as_the_camera_delivered_it_with_its_flag(self) -> None:
        rec = recorder([Track.VIDEO])
        writer = _Writer()
        rec.recorders[0] = {Track.VIDEO: writer}
        lines = io.StringIO()
        rec.metadata[0] = lines
        rec.metadata_frames[0] = 0
        rec.chunks[0] = 0
        rec.frames[0].put(_half_lit(True))
        rec._write_queued()
        rec.settings.unbind(RecorderSettings.start, rec._on_start)
        self.assertTrue(np.all(writer.images[0][:, :4] == 255))
        info, frame = json.loads(lines.getvalue().splitlines()[0]), json.loads(lines.getvalue().splitlines()[1])
        self.assertTrue(info['mirror'])
        self.assertAlmostEqual(frame['tracklets'][0]['roi'][0], 0.1)


class FrameLineTest(unittest.TestCase):
    def line(self, capture: RecordedCapture) -> dict:
        """A capture's frame line as it is written."""
        rec = recorder([Track.VIDEO])
        rec.recorders[0] = {Track.VIDEO: _Writer()}
        lines = io.StringIO()
        rec.metadata[0] = lines
        rec.metadata_frames[0] = 0
        rec._write_metadata(0, capture)
        rec.settings.unbind(RecorderSettings.start, rec._on_start)
        return json.loads(lines.getvalue().splitlines()[1])

    def test_a_fed_frame_s_source_frame_is_written(self) -> None:
        fed = replace(video_frame(0), source_frame=SourceFrame(1, 42))
        self.assertEqual(self.line(RecordedCapture(fed, None, None))['source_frame'], {'chunk': 1, 'number': 42})
        self.assertIsNone(self.line(RecordedCapture(video_frame(0), None, None))['source_frame'])

    def test_a_set_that_came_empty_is_written_as_an_empty_entry_with_its_latency(self) -> None:
        line = self.line(RecordedCapture(video_frame(0), None, None, FramePoses(0, 0.0, {}, 0.05)))
        self.assertEqual((line['poses'], line['pose_latency']), ({}, 0.05))

    def test_a_capture_without_a_set_is_written_as_null(self) -> None:
        self.assertIsNone(self.line(RecordedCapture(video_frame(0), None, None))['poses'])


if __name__ == '__main__':
    unittest.main()
