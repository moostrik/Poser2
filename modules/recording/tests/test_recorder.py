"""`Recorder`: the bound on what waits for the encoders, a capture whose encode fails, the tracks it records, the writers,
and what it writes of a capture: each picture, one that never came filled, the line tracks' rows, the headers, and the
captures' row with each track's latency."""

import csv
import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import CameraTracklets
from modules.recording import CaptureRole, ChunkFiles, ChunkSettings, RecorderSettings, SourceFrame, TrackHeader, line_header
from modules.recording.chunk import CAPTURES, HEADERS, ChunkWriter, finish_unfinished
from modules.recording.recorder import RecState, Recorder
from modules.recording.recording_join import RecordedCapture
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, POSES, TRACKLETS, depth_frame, recorder, video_frame


def joined(rec: Recorder, *items: tuple[Any, Any]) -> RecordedCapture:
    """One capture of the (codec, item) pairs, as the join hands it on: their samples by track."""
    samples = {track: sample for codec, item in items for sample in codec.samples(item) for track in sample.tracks}
    first = next(iter(samples.values()))
    return RecordedCapture(first.cam_id, first.timestamp, samples)


class QueueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.recorder = recorder([CAMERA])
        self.recorder.state = RecState.REC

    def tearDown(self) -> None:
        self.recorder.settings.unbind(RecorderSettings.start, self.recorder._on_start)

    def test_beyond_the_bound_a_capture_is_dropped_whole_and_counted(self) -> None:
        bound: int = 3 * video_frame(0).image.nbytes
        with patch('modules.recording.recorder.HELD', bound):
            for i in range(5):
                self.recorder.submit(CAMERA, video_frame(i))
        self.assertEqual(self.recorder.frames[0].qsize(), 3)
        self.assertEqual([self.recorder.frames[0].get_nowait().timestamp for _ in range(3)], [0.0, 1.0, 2.0])
        self.recorder._update_counts()
        self.assertEqual(self.recorder._drop_warning.total, 2)

    def test_a_capture_left_from_the_last_recording_is_not_in_the_next(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.recorder.temp_path = Path(folder) / 'temp'
            self.recorder.data_path = folder
            self.recorder.submit(CAMERA, video_frame(0))          # came after the last write
            self.recorder._open_recording()
            try:
                self.assertTrue(self.recorder.frames[0].empty())
            finally:
                self.recorder.state = RecState.STOP
                self.recorder._close_recording()

    def test_the_cleanup_of_a_crash_leaves_the_new_recording_alone(self) -> None:
        made = threading.Event()
        reset = self.recorder.recording_join.reset

        def held(*args, **kwargs) -> None:
            made.wait()
            finish_unfinished(*args, **kwargs)

        def after_the_cleanup() -> None:            # the folder is made, no file is open
            made.set()
            assert self.recorder._unfinished is not None
            self.recorder._unfinished.join()
            reset()

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.recorder.temp_path = Path(folder) / 'temp'
            self.recorder.data_path = folder
            left = self.recorder.temp_path / 'left'
            left.mkdir(parents=True)
            with patch('modules.recording.recorder.finish_unfinished', held), \
                    patch.object(self.recorder.recording_join, 'reset', after_the_cleanup):
                self.recorder._open_recording()
            try:
                self.assertFalse(left.exists())
                assert self.recorder.folder_path is not None
                self.assertTrue(self.recorder.folder_path.is_dir())
            finally:
                self.recorder.state = RecState.STOP
                self.recorder._close_recording()

    def test_a_start_that_fails_is_given_up_once(self) -> None:
        self.recorder.state = RecState.START
        self.recorder.settings.recording = True
        self.recorder._open_recording = lambda: (_ for _ in ()).throw(OSError('no disk'))  # pyright: ignore[reportAttributeAccessIssue]
        with self.assertLogs('modules.recording.recorder', 'ERROR'):
            self.recorder._begin()
        self.assertEqual(self.recorder.state, RecState.IDLE)
        self.assertFalse(self.recorder.settings.recording)


class SplitTimerTest(unittest.TestCase):
    """A recorder with chunks fires its own split every `split_seconds` of a recording, from its deadline."""

    def setUp(self) -> None:
        self.recorder = recorder([CAMERA], chunks=True)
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
        rec = recorder([CAMERA])
        rec.state = RecState.REC
        rec._chunk_start = time.perf_counter() - 1000.0
        rec._update_recording()
        self.assertFalse(rec.split_requested.is_set())
        self.assertIsNone(rec._split_at)
        self.assertIsNone(rec.chunk_settings)


class WriterTest(unittest.TestCase):
    def writer(self) -> video.StreamWriter:
        return video.StreamWriter(video.PixelFormat.COLOR, video.Fidelity.RECORDER, video.Hardware.CPU, codec=video.ClipCodec.H264)

    def test_a_dead_encoder_ends_the_writer_and_stop_returns(self) -> None:
        writer = self.writer()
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
        writer = self.writer()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            writer.start(str(Path(folder) / 'out.mp4'), 30.0)
            writer.stop()
            self.assertFalse(writer.thread is not None and writer.thread.is_alive())


class TracksTest(unittest.TestCase):
    """The tracks a recorder records: those of the producers it is handed."""

    def tearDown(self) -> None:
        for rec in getattr(self, 'made', []):
            rec.settings.unbind(RecorderSettings.start, rec._on_start)

    def make(self, codecs: list) -> Recorder:
        settings = RecorderSettings()
        settings.video_encoder = video.Hardware.iGPU
        settings.keyframe_interval = 1
        rec = Recorder(settings, 1, codecs)
        self.made: list[Recorder] = [*getattr(self, 'made', []), rec]
        return rec

    def test_a_writer_per_picture_track_and_a_file_per_line_track(self) -> None:
        rec = self.make([DEPTH_CAMERA, TRACKLETS, POSES])
        self.assertEqual(list(rec.writers[0]), ['color', 'depth', 'confidence'])
        self.assertEqual([h.name for h in rec.lines], ['readings', 'tracklets', 'poses'])
        self.assertEqual(rec.anchor, 'color')

    def test_a_recorder_without_depth_records_the_color_alone(self) -> None:
        rec = self.make([CAMERA])
        self.assertEqual([h.name for h in rec.pictures], ['color'])
        rec.state = RecState.REC
        rec.recording_join._queue = rec.recording_join._take
        rec.submit(CAMERA, video_frame(0))
        self.assertEqual(sorted(rec.frames[0].get_nowait().samples), ['color', 'readings'])

    def test_two_tracks_of_one_name_are_refused(self) -> None:
        class Twice:
            headers: list[TrackHeader] = [line_header('readings', CaptureRole.FOLLOWS, ())]
        with self.assertRaises(ValueError):
            self.make([CAMERA, Twice()])
        for own in (CAPTURES, HEADERS):
            with self.subTest(own=own), self.assertRaises(ValueError):
                self.make([CAMERA, type('Own', (), {'headers': [line_header(own, CaptureRole.FOLLOWS, ())]})()])

    def test_tracklets_that_are_not_straight_are_an_error(self) -> None:
        rec = self.make([CAMERA, TRACKLETS])
        rec.state = RecState.REC
        rec.recording_join._queue = rec.recording_join._take
        rec.submit(TRACKLETS, CameraTracklets(0, 1.0, [], straightened=True))
        with self.assertRaisesRegex(ValueError, 'straightened tracklets only'):
            rec.submit(TRACKLETS, CameraTracklets(0, 1.0, [], straightened=False))


class _Writer(video.StreamWriter):
    """A writer that keeps what it is handed."""
    def __init__(self) -> None:
        super().__init__(video.PixelFormat.COLOR, video.Fidelity.RECORDER, video.Hardware.CPU, codec=video.ClipCodec.H264)
        self.images: list[np.ndarray] = []

    def submit_frame(self, image: np.ndarray, nv12: bool = False) -> None:
        self.images.append(image)


class WriteTest(unittest.TestCase):
    """What the recorder writes of a capture, into writers of its own and its chunk's rows in a folder."""

    def setUp(self) -> None:
        self.recorder = recorder([DEPTH_CAMERA, TRACKLETS])
        self.addCleanup(self.recorder.settings.unbind, RecorderSettings.start, self.recorder._on_start)
        self.writers: dict[str, _Writer] = {name: _Writer() for name in ('color', 'depth', 'confidence')}
        self.recorder.writers[0] = dict(self.writers)
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.files = ChunkFiles(Path(folder.name), 0, 0)
        self.rows = ChunkWriter(self.files, 60.0, self.recorder.headers)
        self.addCleanup(self.rows.close)
        self.recorder.rows[0] = self.rows
        self.recorder.chunks[0] = 0
        self.recorder._last[0] = {}
        self.recorder._infos[0] = {}

    def lines(self, name: str) -> list[dict]:
        """A track's rows as written so far, `captures` among them; their cells as text."""
        for file in self.rows._files.values():
            file.flush()
        with self.files.line(name).open(encoding='utf-8', newline='') as file:
            return list(csv.DictReader(file))

    def headers(self) -> dict:
        return json.loads(self.files.headers.read_text(encoding='utf-8'))

    def test_a_capture_s_pictures_rows_headers_and_captures_row_with_each_track_s_latency(self) -> None:
        self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, video_frame(1)), (DEPTH_CAMERA, depth_frame(1500, 1.0)),
                                               (TRACKLETS, CameraTracklets(0, 1.0, [], arrival=1.05, straightened=True))))
        headers = self.headers()
        self.assertEqual([h['name'] for h in headers['tracks']], ['color', 'readings', 'depth', 'confidence', 'tracklets'])
        self.assertEqual(headers['tracks'][0]['info']['width'], 896)
        self.assertEqual(headers['tracks'][1]['columns'][:4], ['tilt', 'roll', 'exposure', 'iso'])
        [line] = self.lines(CAPTURES)
        self.assertEqual((line['frame'], line['timestamp']), ('0', '1.0'))
        self.assertEqual([line[name] for name in ('color', 'readings', 'depth', 'confidence', 'tracklets')], ['1'] * 5)
        self.assertAlmostEqual(float(line['color_latency']), 0.01)
        self.assertAlmostEqual(float(line['depth_latency']), 0.02)
        self.assertAlmostEqual(float(line['tracklets_latency']), 0.05)
        self.assertEqual(int(self.writers['depth'].images[0][0, 0]), 500)       # 1500 mm in 3 mm codes
        [readings] = self.lines('readings')
        self.assertEqual((readings['frame'], readings['exposure'], readings['source_chunk']), ('0', '1000', ''))
        self.assertEqual(self.lines('tracklets'), [])               # it ran, with nobody in it

    def test_a_picture_whose_sample_never_came_is_filled_and_absent_from_the_latencies(self) -> None:
        self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, video_frame(0)), (DEPTH_CAMERA, depth_frame(1500, 0.0))))
        self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, video_frame(1))))     # its depth never came
        _, line = self.lines(CAPTURES)
        self.assertEqual([line[name] for name in ('color', 'readings', 'depth', 'confidence', 'tracklets')], ['1', '1', '0', '0', '0'])
        self.assertEqual(line['depth_latency'], '')
        filled = self.writers['depth'].images[1]
        self.assertEqual((filled.shape, int(filled.max())), (self.writers['depth'].images[0].shape, 0))
        self.assertEqual(int(self.writers['confidence'].images[1].max()), 0)
        self.assertEqual(self.lines('tracklets'), [])               # no sample came

    def test_a_sample_without_its_arrival_has_a_latency_of_null(self) -> None:
        self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, replace(video_frame(0), arrival=None)),
                                               (DEPTH_CAMERA, depth_frame(1500, 0.0))))
        [line] = self.lines(CAPTURES)
        self.assertEqual((line['color'], line['color_latency']), ('1', ''))

    def test_a_fed_frame_s_source_frame_is_written(self) -> None:
        self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, replace(video_frame(0), source_frame=SourceFrame(1, 42))),
                                               (DEPTH_CAMERA, depth_frame(1500, 0.0))))
        [readings] = self.lines('readings')
        self.assertEqual((readings['source_chunk'], readings['source_frame']), ('1', '42'))

    def test_a_capture_whose_encode_fails_is_dropped_whole_counted_and_logged_once(self) -> None:
        broken = replace(depth_frame(1000, 0.0), confidence=None)
        with self.assertLogs('modules.recording.recorder', 'ERROR') as logs:
            for _ in range(2):
                self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, video_frame(0)), (DEPTH_CAMERA, broken)))
        self.recorder._update_counts()
        self.assertEqual(self.recorder._drop_warning.total, 2)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(self.lines(CAPTURES), [])
        self.assertFalse(self.files.headers.exists())
        self.assertEqual(self.writers['color'].images, [])

    def test_the_first_capture_without_a_picture_to_fill_its_missing_one_is_dropped(self) -> None:
        with self.assertLogs('modules.recording.recorder', 'ERROR'):
            self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, video_frame(0))))
        self.assertEqual(self.writers['color'].images, [])

    def test_a_frame_is_stored_as_the_camera_delivered_it(self) -> None:
        frame = video_frame(0)
        self.recorder._write_capture(0, joined(self.recorder, (DEPTH_CAMERA, frame), (DEPTH_CAMERA, depth_frame(1500, 0.0))))
        self.assertIs(self.writers['color'].images[0], frame.image)


if __name__ == '__main__':
    unittest.main()
