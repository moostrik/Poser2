"""`StreamReader`: a range starts at its frame, no decoder outlives a reader, a stalled decoder is logged, and a file's
frame count is exact."""

import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from threading import Event
from typing import Callable
from unittest import mock

import numpy as np

from modules import video
from modules.video import StreamReader
from modules.video.process import run
from modules.video.stream import stream_reader


def make_clip(path: str, frames: int, shape: tuple[int, int, int] = (48, 64, 3)) -> None:
    writer = video.ClipWriter(path, 30.0, video.h264_encode(video.Hardware.CPU))
    for _ in range(frames):
        writer.add(np.zeros(shape, np.uint8))
    writer.close()


def wait_for(condition, seconds: float = 5.0) -> bool:
    deadline: float = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def silent(_args: list[str], stdin: int, stdout: int) -> subprocess.Popen:
    """A decoder that runs and gives no frame."""
    return subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)


class FixedSchedule:
    """Frame `n` due at `origin + offsets[n]`; `delay` moves the origin and sums what it moved."""
    def __init__(self, origin: float, offsets: list[float]) -> None:
        self.origin: float = origin
        self.offsets: list[float] = offsets
        self.delayed: float = 0.0

    def moment(self, cam_id: int, frame_id: int) -> float | None:
        return self.origin + self.offsets[frame_id] if frame_id < len(self.offsets) else None

    def catch_up(self, cam_id: int, frame_id: int, now: float) -> float:
        due: float = self.origin + self.offsets[frame_id]
        late: float = max(now - due, 0.0)
        self.origin += late
        self.delayed += late
        return due + late

    def held(self, cam_id: int, frame_id: int) -> bool:
        return False


@unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
class StreamReaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path: str = os.path.join(self.folder.name, 'clip.mp4')
        make_clip(self.path, 30)
        self.frames: list[int] = []

    def tearDown(self) -> None:
        self.folder.cleanup()

    def test_the_frame_count_is_exact_in_every_container(self) -> None:
        for name in ('count.mp4', 'count.mkv', 'count.h264'):     # stored, counted by packets, a raw stream
            path = os.path.join(self.folder.name, name)
            make_clip(path, 37)
            self.assertEqual(video.probe(path).frames, 37, name)

    def reader(self, fps: float = 1000.0) -> StreamReader:
        return StreamReader(0, 'video', lambda _c, _t, _f, _chunk, frame_id: self.frames.append(frame_id), True, fps=fps)

    def test_a_reader_stopped_before_it_plays_ends_its_decoder(self) -> None:
        reader = self.reader()
        reader.load(self.path, 0)
        self.assertTrue(wait_for(reader.is_loaded))
        process = reader.ffmpeg_process
        assert process is not None
        reader.stop()
        reader.join()
        self.assertIsNotNone(process.poll())
        self.assertFalse(reader.is_loaded())

    def test_a_stop_does_not_wait_for_the_decoder_of_a_reader_that_never_played(self) -> None:
        reader = self.reader()
        reader.load(self.path, 0)
        self.assertTrue(wait_for(reader.is_loaded))
        process = reader.ffmpeg_process
        assert process is not None
        wait = process.wait
        process.wait = lambda timeout=None: (time.sleep(0.5), wait(timeout))[1]     # it is slow to end
        started: float = time.perf_counter()
        reader.stop()
        self.assertLess(time.perf_counter() - started, 0.1)
        self.assertFalse(reader.is_stopped())
        reader.join()
        self.assertTrue(reader.is_stopped())
        self.assertIsNotNone(process.poll())

    def test_a_reader_stopped_during_its_load_ends_its_decoder(self) -> None:
        reader = self.reader()
        reader.load(self.path, 0)
        reader.stop()
        reader.join()
        self.assertFalse(reader.is_loaded())

    def test_a_reader_is_loaded_when_its_first_frame_is_in_and_plays_it_first(self) -> None:
        path: str = os.path.join(self.folder.name, 'steps.mp4')
        writer = video.ClipWriter(path, 30.0, video.h264_encode(video.Hardware.CPU))
        for i in range(5):
            writer.add(np.full((48, 64, 3), 20 + 50 * i, np.uint8))
        writer.close()
        go = Event()
        read = StreamReader._read_frame

        def held(reader: StreamReader, frames_in: io.FileIO) -> np.ndarray | None:
            go.wait(5.0)
            return read(reader, frames_in)

        came: list[tuple[int, int]] = []        # each frame's number, and the one its picture says
        reader = StreamReader(0, 'video', lambda _c, _t, frame, _chunk, frame_id:
                              came.append((frame_id, round((int(np.median(frame)) - 20) / 50))), True, fps=1000.0)
        with mock.patch.object(StreamReader, '_read_frame', held):
            reader.load(path, 0)
            self.assertTrue(wait_for(lambda: reader.ffmpeg_process is not None))
            time.sleep(0.2)
            self.assertFalse(reader.is_loaded())        # its decoder runs, its first frame is not read
            go.set()
            self.assertTrue(wait_for(reader.is_loaded))
        self.assertIsNotNone(reader._first)
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual(came, [(i, i) for i in range(5)])

    def test_a_stop_during_a_load_whose_decoder_gives_no_frame_ends_it(self) -> None:
        reader = self.reader()
        with mock.patch.object(stream_reader, 'popen', silent):
            reader.load(self.path, 0)
            self.assertTrue(wait_for(lambda: reader.ffmpeg_process is not None))
        process = reader.ffmpeg_process
        assert process is not None
        time.sleep(0.1)
        self.assertFalse(reader.is_loaded())
        started: float = time.perf_counter()
        with self.assertNoLogs('modules.video.stream.stream_reader', 'ERROR'):
            reader.stop()
            reader.join()
        self.assertLess(time.perf_counter() - started, 2.0)
        self.assertIsNotNone(process.poll())
        self.assertFalse(reader.is_loaded())
        self.assertTrue(reader.is_stopped())

    def test_a_file_that_cannot_be_opened_fails_its_load(self) -> None:
        cut: str = os.path.join(self.folder.name, 'cut.mp4')
        with open(cut, 'wb') as file:
            file.write(b'not a clip')
        for path in (os.path.join(self.folder.name, 'missing.mp4'), cut):
            reader = self.reader()
            with self.assertLogs('modules.video.stream.stream_reader', 'ERROR') as logs:
                reader.load(path, 0)
                self.assertTrue(wait_for(reader.has_failed))
                reader.join()
            self.assertIn(os.path.basename(path), logs.output[0])
            self.assertFalse(reader.is_loaded())
            self.assertTrue(reader.is_stopped())

    def test_a_decoder_that_fails_before_its_first_frame_fails_the_load(self) -> None:
        def failing(_args: list[str], stdin: int, stdout: int) -> subprocess.Popen:
            return subprocess.Popen([sys.executable, '-c', 'import sys; sys.exit(1)'], stdin=stdin, stdout=stdout, stderr=subprocess.PIPE)
        reader = self.reader()
        with mock.patch.object(stream_reader, 'popen', failing), self.assertLogs('modules.video.stream.stream_reader', 'ERROR') as logs:
            reader.load(self.path, 0)
            self.assertTrue(wait_for(reader.has_failed))
            reader.join()
        self.assertIn('gave no frame', logs.output[0])
        self.assertIsNone(reader.ffmpeg_process)

    def test_a_range_past_the_stream_s_end_is_loaded_and_plays_nothing(self) -> None:
        reader = self.reader()
        reader.load(self.path, 0, 60)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual(self.frames, [])

    def test_an_empty_range_is_loaded_and_plays_nothing(self) -> None:
        reader = self.reader()
        reader.load(self.path, 0, 12, 12)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual(self.frames, [])

    def test_a_schedule_sets_when_each_frame_comes_never_out_of_order(self) -> None:
        schedule = FixedSchedule(time.perf_counter() + 0.5, [0.0, 0.02, 0.01, 0.04])     # frame 2 due before frame 1
        came: list[tuple[int, float]] = []
        reader = StreamReader(0, 'video', lambda _c, _t, _f, _chunk, frame_id: came.append((frame_id, time.perf_counter())), True,
                              fps=30.0, schedule=schedule)
        reader.load(self.path, 0, 0, 4)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual([frame for frame, _ in came], [0, 1, 2, 3])
        self.assertGreaterEqual(came[1][1], schedule.origin + 0.02 - 0.002)
        self.assertGreaterEqual(came[2][1], came[1][1])
        self.assertGreaterEqual(came[3][1], schedule.origin + 0.04 - 0.002)

    def test_a_reader_behind_its_schedule_delays_it(self) -> None:
        schedule = FixedSchedule(time.perf_counter() - 1.0, [0.0, 0.01])      # both a second overdue
        reader = StreamReader(0, 'video', lambda _c, _t, _f, _chunk, frame_id: None, True, fps=1000.0, schedule=schedule)
        reader.load(self.path, 0, 0, 2)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertGreater(schedule.delayed, 0.9)

    def test_a_stop_ends_a_reader_waiting_on_its_decoder(self) -> None:
        schedule = FixedSchedule(time.perf_counter() + 60.0, [0.0] * 30)     # its first frame a minute away
        reader = StreamReader(0, 'video', lambda *_: None, True, fps=30.0, schedule=schedule)
        reader.load(self.path, 0)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        time.sleep(0.1)
        process = reader.ffmpeg_process
        reader.stop()
        self.assertTrue(wait_for(lambda: process is not None and process.poll() is not None))
        self.assertTrue(wait_for(lambda: not reader.is_playing()))       # the reader's thread ends too
        reader.join()

    def test_a_stop_ends_a_reader_waiting_near_its_frames_moment_at_once(self) -> None:
        schedule = FixedSchedule(0.0, [0.0] * 30)
        handed: list[int] = []
        reader = StreamReader(0, 'video', lambda _c, _t, _f, _chunk, frame_id: handed.append(frame_id), True, fps=30.0,
                              schedule=schedule)
        reader.load(self.path, 0)
        self.assertTrue(wait_for(reader.is_loaded))
        schedule.origin = time.perf_counter() + 0.05        # its first frame 50 ms away
        reader.play()
        time.sleep(0.04)                                    # within the last timer tick before that moment
        thread = reader._play_thread
        assert thread is not None
        stopped: float = time.perf_counter()
        reader.stop()
        thread.join(1.0)
        ended: float = time.perf_counter() - stopped
        reader.join()
        self.assertFalse(thread.is_alive())
        self.assertEqual(handed, [])                        # woken by the stop, not by the moment
        self.assertLess(ended, 0.005)

    def test_a_frame_goes_out_at_the_moment_the_schedule_moved_to_while_it_waited(self) -> None:
        schedule = FixedSchedule(0.0, [0.0, 0.0])
        came: list[float] = []
        reader = StreamReader(0, 'video', lambda *_: came.append(time.perf_counter()), True, fps=30.0, schedule=schedule)
        reader.load(self.path, 0, 0, 2)
        self.assertTrue(wait_for(reader.is_loaded))
        due: float = time.perf_counter() + 0.6
        schedule.origin = due
        reader.play()
        time.sleep(0.3)
        schedule.origin = due + 0.045
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual(len(came), 2)
        self.assertGreaterEqual(came[0], due + 0.045)
        self.assertLess(came[0], due + 0.06)
        self.assertEqual(schedule.delayed, 0.0)

    def test_a_stop_ends_the_wait_for_a_moved_moment(self) -> None:
        schedule = FixedSchedule(0.0, [0.0] * 30)
        came: list[int] = []
        reader = StreamReader(0, 'video', lambda _c, _t, _f, _chunk, frame_id: came.append(frame_id), True, fps=30.0, schedule=schedule)
        reader.load(self.path, 0)
        self.assertTrue(wait_for(reader.is_loaded))
        due: float = time.perf_counter() + 0.4
        schedule.origin = due
        reader.play()
        time.sleep(0.2)
        schedule.origin = due + 60.0
        time.sleep(0.3)                             # past the first moment: it waits for the moved one
        self.assertTrue(reader.is_playing())
        thread = reader._play_thread
        assert thread is not None
        reader.stop()
        thread.join(1.0)
        self.assertFalse(thread.is_alive())
        reader.join()
        self.assertEqual(came, [])

    def test_nv12_comes_packed_at_half_the_bytes(self) -> None:
        shapes: list[tuple[int, ...]] = []
        reader = StreamReader(0, 'video', lambda _c, _t, frame, _chunk, _i: shapes.append(frame.shape), True, fps=1000.0, nv12=True)
        reader.load(self.path, 0, 0, 2)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual(shapes, [(72, 64), (72, 64)])

    def test_a_decoder_that_gives_no_frame_is_logged(self) -> None:
        reader = self.reader()
        with mock.patch.object(stream_reader, 'STALL_SECONDS', 0.2), mock.patch.object(stream_reader, 'popen', silent), \
                self.assertLogs('modules.video.stream.stream_reader', 'ERROR') as logs:
            reader.load(self.path, 0)
            logged: bool = wait_for(lambda: len(logs.output) > 0)
            reader.stop()
            reader.join()
        self.assertTrue(logged)
        self.assertIn('clip.mp4', logs.output[0])
        self.assertIn('CPU', logs.output[0])
        self.assertIsNone(reader.ffmpeg_process)
        self.assertEqual(self.frames, [])

    def test_a_frame_callback_that_raises_is_logged_and_the_reader_plays_on(self) -> None:
        def fail(_c, _t, _f, _chunk, frame_id: int) -> None:
            self.frames.append(frame_id)
            raise ValueError('callback broke')
        reader = StreamReader(0, 'video', fail, True, fps=1000.0)
        reader.load(self.path, 0, 0, 5)
        self.assertTrue(wait_for(reader.is_loaded))
        process = reader.ffmpeg_process
        assert process is not None
        with self.assertLogs('modules.video.stream.stream_reader', 'ERROR') as logs:
            reader.play()
            self.assertTrue(wait_for(lambda: not reader.is_playing()))
            reader.join()
        self.assertEqual(self.frames, [0, 1, 2, 3, 4])
        self.assertEqual(len(logs.output), 5)
        self.assertIn('callback broke', logs.output[0])
        self.assertIsNotNone(process.poll())
        self.assertFalse(reader.is_loaded())

    def test_a_reader_that_ends_its_decoder_at_its_end_frame_logs_nothing(self) -> None:
        """A clip larger than the pipe holds, so the decoder is still writing when the reader ends it."""
        path: str = os.path.join(self.folder.name, 'long.mp4')
        make_clip(path, 120, (480, 640, 3))
        reader = self.reader()
        reader.load(path, 0, 0, 5)
        self.assertTrue(wait_for(reader.is_loaded))
        with self.assertNoLogs('modules.video.stream.stream_reader', 'ERROR'):
            reader.play()
            self.assertTrue(wait_for(lambda: not reader.is_playing()))
            reader.join()
            time.sleep(0.3)         # the decoder's last error lines, read on their own thread
        self.assertEqual(self.frames, [0, 1, 2, 3, 4])

    def test_a_range_counts_from_its_first_frame(self) -> None:
        reader = self.reader()
        reader.load(self.path, 0, 12, 15)
        self.assertTrue(wait_for(reader.is_loaded))
        reader.play()
        self.assertTrue(wait_for(lambda: not reader.is_playing()))
        reader.join()
        self.assertEqual(self.frames, [12, 13, 14])


class SeekTest(unittest.TestCase):
    """A seek hands out each frame once, numbered as in the file: each frame's picture holds its number in bits,
    a column each."""
    COUNT: int = 90
    FIRST: int = 47         # no keyframe
    BITS: int = 8

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)

    def picture(self, number: int, shape: tuple[int, int], low: int, high: int) -> np.ndarray:
        columns: np.ndarray = np.arange(shape[1]) * self.BITS // shape[1]
        row: np.ndarray = np.where(number >> columns & 1, high, low)
        return np.tile(row, (shape[0], 1)).astype(np.uint16 if high > 255 else np.uint8)

    def number(self, picture: np.ndarray, middle: int) -> int:
        row: np.ndarray = (picture[..., 0] if picture.ndim == 3 else picture)[picture.shape[0] // 2]
        centers: list[int] = [(2 * bit + 1) * len(row) // (2 * self.BITS) for bit in range(self.BITS)]
        return sum(1 << bit for bit, center in enumerate(centers) if row[center] > middle)

    def check(self, path: str, pixel_format: video.PixelFormat, decoder: video.Hardware, first: int = FIRST) -> None:
        """Each frame from `first` on comes once, and is the one its number says."""
        read: list[tuple[int, int]] = []
        middle: int = 2000 if pixel_format == video.PixelFormat.GRAY12 else 128
        reader = StreamReader(0, 'stream', lambda _c, _t, frame, _chunk, number: read.append((number, self.number(frame, middle))),
                              pixel_format == video.PixelFormat.COLOR, decoder, 1000.0, pixel_format)
        reader.load(path, 0, first)
        self.assertTrue(wait_for(reader.is_loaded))
        with self.assertNoLogs('modules.video.stream.stream_reader', 'ERROR'):
            reader.play()
            self.assertTrue(wait_for(lambda: not reader.is_playing(), 20.0))
            reader.join()
        self.assertEqual(read, [(number, number) for number in range(first, self.COUNT)])

    @unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
    def test_a_recorded_track_s_file_of_each_pixel_format(self) -> None:
        shape: tuple[int, int] = (304, 480)
        tracks: list[tuple[str, video.PixelFormat, video.Fidelity, int, Callable[[int], np.ndarray]]] = [
            ('color', video.PixelFormat.COLOR, video.Fidelity.RECORDER, 0,
             lambda i: np.stack([self.picture(i, shape, 30, 220)] * 3, axis=2)),
            ('depth', video.PixelFormat.GRAY12, video.Fidelity.LOSSY, 10, lambda i: self.picture(i, shape, 1000, 3000)),
            ('confidence', video.PixelFormat.GRAY, video.Fidelity.LOSSY, 0, lambda i: self.picture(i, shape, 30, 220))]
        for title, pixel_format, fidelity, quality, picture in tracks:
            part: str = os.path.join(self.folder.name, f'{title}.part.mp4')
            writer = video.StreamWriter(pixel_format, fidelity, video.Hardware.iGPU, keyframe_interval=30, quality=quality,
                                        codec=video.ClipCodec.H264)
            writer.start(part, 60.0)                # its frames' stamps, in ms, are rounded
            for i in range(self.COUNT):
                writer.submit_frame(picture(i))
            writer.stop()
            self.assertFalse(writer.failed)
            path: str = os.path.join(self.folder.name, f'0_{title}_000.mp4')
            run(['-i', part, '-map', '0:v:0', '-c', 'copy', path])     # as the recorder finishes a chunk
            with self.subTest(track=title):
                self.check(path, pixel_format, video.Hardware.iGPU)

    @unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
    def test_an_8_bit_picture_reads_the_same_on_each_chip_as_on_the_cpu(self) -> None:
        shape: tuple[int, int] = (304, 480)
        rng: np.random.Generator = np.random.default_rng(1)
        noise: np.ndarray = rng.integers(0, 40, (*shape, 3), np.uint8)     # so a chip's rounding would show
        # the decoded pictures: BGR is converted from them, from NV12 off a chip and from planar YUV off the CPU
        tracks: list[tuple[str, video.PixelFormat, video.Fidelity, bool, Callable[[int], np.ndarray]]] = [
            ('color', video.PixelFormat.COLOR, video.Fidelity.RECORDER, True,
             lambda i: np.stack([self.picture(i, shape, 30, 180)] * 3, axis=2) + noise),
            ('masks', video.PixelFormat.GRAY, video.Fidelity.LOSSY, False,
             lambda i: self.picture(i, shape, 0, 215) + noise[..., 0])]
        chips: list[video.Hardware] = [video.Hardware.iGPU, video.Hardware.GPU]
        for title, pixel_format, fidelity, nv12, picture in tracks:
            path: str = os.path.join(self.folder.name, f'0_{title}_000.mp4')
            writer = video.StreamWriter(pixel_format, fidelity, video.Hardware.CPU, codec=video.ClipCodec.H264)
            writer.start(path, 60.0)
            for i in range(self.COUNT):
                writer.submit_frame(picture(i))
            writer.stop()
            self.assertFalse(writer.failed)
            cpu: list[np.ndarray] = self.read(path, pixel_format, nv12, video.Hardware.CPU)
            self.assertEqual(len(cpu), self.COUNT - self.FIRST)
            for chip in chips:
                if not video.decoder_works(chip, path):
                    continue
                with self.subTest(track=title, nv12=nv12, chip=chip.value):
                    on_chip: list[np.ndarray] = self.read(path, pixel_format, nv12, chip)
                    self.assertEqual(len(on_chip), len(cpu))
                    self.assertTrue(all(np.array_equal(a, b) for a, b in zip(on_chip, cpu)))

    def read(self, path: str, pixel_format: video.PixelFormat, nv12: bool, decoder: video.Hardware) -> list[np.ndarray]:
        """The frames from `FIRST` on, as the reader hands them out."""
        read: list[np.ndarray] = []
        reader = StreamReader(0, 'stream', lambda _c, _t, frame, _chunk, _number: read.append(frame.copy()),
                              pixel_format == video.PixelFormat.COLOR, decoder, 1000.0, pixel_format, nv12=nv12)
        reader.load(path, 0, self.FIRST)
        self.assertTrue(wait_for(reader.is_loaded))
        with self.assertNoLogs('modules.video.stream.stream_reader', 'ERROR'):
            reader.play()
            self.assertTrue(wait_for(lambda: not reader.is_playing(), 20.0))
            reader.join()
        return read

    @unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
    def test_a_clip_plays(self) -> None:
        path: str = os.path.join(self.folder.name, '0_color_000.mp4')
        writer = video.ClipWriter(path, 30.0, video.h264_encode(video.Hardware.CPU))
        for i in range(self.COUNT):
            writer.add(np.stack([self.picture(i, (48, 64), 30, 220)] * 3, axis=2))
        writer.close()
        self.check(path, video.PixelFormat.COLOR, video.Hardware.CPU)

    @unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
    def test_a_seek_lands_on_its_frame_on_a_timescale_of_one_over_the_rate(self) -> None:
        """At 23 fps half a frame is no whole number of microseconds: frames where 23 divides 2k - 1 and next to it."""
        clip: str = os.path.join(self.folder.name, 'clip.mp4')
        writer = video.ClipWriter(clip, 23.0, video.h264_encode(video.Hardware.CPU))     # with B-frames
        for i in range(self.COUNT):
            writer.add(np.stack([self.picture(i, (48, 64), 30, 220)] * 3, axis=2))
        writer.close()
        path: str = os.path.join(self.folder.name, '0_color_000.mp4')
        run(['-i', clip, '-map', '0:v:0', '-c', 'copy', '-video_track_timescale', '23', path])
        for first in (11, 12, 13, 47):
            with self.subTest(first=first):
                self.check(path, video.PixelFormat.COLOR, video.Hardware.CPU, first)


if __name__ == '__main__':
    unittest.main()
