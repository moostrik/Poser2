"""One ffmpeg decoder process read frame by frame: the reader of one camera recording stream, paced
on `perf_counter` and handing each frame to a callback with its index. It paces on its own at `fps`
from its start, or on a `FrameSchedule` it is given, which several readers can share."""

import io
import logging
import math
import os
import subprocess
import time
from threading import Thread, Event, Lock
from typing import Callable, Protocol

import numpy as np

from modules.utils import Waker

from .picture_format import PixelFormat, decode_pix_fmt, frame_bytes, p012_to_gray12
from ..hardware import DOWNLOAD_FILTER, Hardware, hwaccel_args
from ..probe import probe
from ..process import ErrorReader, big_pipe, popen, read_exactly

logger = logging.getLogger(__name__)

# (cam_id, frame_type, frame, chunk_id, frame_id): a stream knows which camera and kind it is
# reading for and says so with every frame, the kind being whatever the caller passed in.
StreamFrameCallback = Callable[[int, object, np.ndarray, int, int], None]

STALL_SECONDS: float = 3.0      # how long a read may wait for its frame before the reader logs a stalled decoder
CLOSE_TIMEOUT: float = 5.0      # s a terminated decoder may take to end before it is killed


def seek_time(frame: int, fps: float) -> str:
    """The `-ss` that starts a read at `frame`: half a frame early, as the seek takes the first frame at or after it
    and stamps are rounded, in whole microseconds rounded up. ffmpeg cuts `-ss` to whole microseconds, which on a
    timescale of 1 / fps can take half a frame below its tick's middle and land a frame early."""
    micro: int = math.ceil((frame - 0.5) / fps * 1_000_000 - 1e-3)     # float noise is not a microsecond
    return f'{micro // 1_000_000}.{micro % 1_000_000:06d}'


class FrameSchedule(Protocol):
    """When the readers of a recording hand their frames over, on `perf_counter`."""
    def moment(self, cam_id: int, frame_id: int) -> float | None:
        """When frame `frame_id` of camera `cam_id` is due; None where the schedule does not know it."""
        ...

    def catch_up(self, cam_id: int, frame_id: int, now: float) -> float:
        """A reader found its frame overdue at `now`: every frame of the schedule comes later, as far as that frame
        is still behind on the schedule as it stands, so two readers late for one stall move it once. The
        frame's moment after it."""
        ...

    def held(self, cam_id: int, frame_id: int) -> bool:
        """The schedule is paused short of the frame: it is not due until the schedule goes on or steps to it, and
        its readers are woken then (`wake`)."""
        ...


class StreamReader:
    def __init__(self, cam_id: int, frame_type: object, frame_callback: StreamFrameCallback, color: bool,
                 decoder: Hardware = Hardware.CPU, fps: float = 0.0,
                 pixel_format: PixelFormat = PixelFormat.COLOR, schedule: FrameSchedule | None = None,
                 nv12: bool = False) -> None:
        """It reads the file's first video stream. ``pixel_format``: the stream's
        pictures, handed over as the writer took them; a color one decodes to BGR with ``color``, or with ``nv12`` to
        packed NV12 (H * 3 / 2, W), otherwise to gray.
        ``schedule``: when each frame is due, in place of every 1 / ``fps`` from the reader's start, for the frames it
        knows."""
        self.frame_callback: StreamFrameCallback = frame_callback
        self.schedule: FrameSchedule | None = schedule
        self.pixel_format: PixelFormat = pixel_format
        self.nv12: bool = nv12 and color and pixel_format == PixelFormat.COLOR
        self.color: bool = color and pixel_format == PixelFormat.COLOR

        self.cam_id: int = cam_id
        self.frame_type: object = frame_type
        self.channels: int = 1
        self.decoder: Hardware = decoder
        # A chip's 8-bit picture is copied off it by a filter
        self._on_chip: bool = pixel_format != PixelFormat.GRAY12 and bool(hwaccel_args(decoder))

        self.ffmpeg_process: subprocess.Popen | None = None
        self._frames_in: io.FileIO | None = None     # the decoder's frames, through the 8 MB pipe
        self.bytes_per_frame: int = 0
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.fps: float = fps

        self._load_lock: Lock = Lock()
        self._load_thread: Thread | None = None
        self._loading: bool = False                     # the load's thread has the decoder and closes it at a stop
        self._loaded: bool = False
        self._failed: bool = False
        self._first: np.ndarray | None = None           # the first frame, read by the load; none of an empty range

        self._play_thread: Thread | None = None
        self._close_thread: Thread | None = None        # closes one loaded and not played, at `stop`
        self.stop_event = Event()
        self._waker: Waker = Waker()      # wakes the play thread's wait for a frame's moment on stop
        self._ending: Event = Event()     # the reader ends its decoder: the decoder's error lines after it are of that end

        self._watch_thread: Thread | None = None
        self._reading: Event = Event()          # a read waits for its frame
        self._read_progress: Event = Event()    # set as a read starts and as it ends, and when the decoder is ended
        self._closed: Event = Event()

        self.video_file: str = ''
        self.chunk_id: int
        self.start_frame: int = 0
        self.end_frame: int | None = None

    def is_loaded(self) -> bool:
        """The decoder runs and its first frame is in."""
        with self._load_lock:
            return self._loaded and self.ffmpeg_process is not None

    def has_failed(self) -> bool:
        """Its load failed: it never plays. One stopped during its load has not failed."""
        with self._load_lock:
            return self._failed

    def is_loading(self) -> bool:
        return self._load_thread is not None and self._load_thread.is_alive()

    def is_playing(self) -> bool:
        return self._play_thread is not None and self._play_thread.is_alive()

    def is_stopped(self) -> bool:
        return not self.is_loading() and not self.is_playing() and (self._close_thread is None or not self._close_thread.is_alive())

    def load(self, video_file: str, chunk_id: int, start_frame: int = 0, end_frame: int | None = None) -> None:
        self.video_file, self.chunk_id, self.start_frame, self.end_frame = video_file, chunk_id, start_frame, end_frame
        self._loading = True
        self._load_thread = Thread(target=self._load, name='StreamReader load')
        self._watch_thread = Thread(target=self._watch, name='StreamReader watch')
        self._load_thread.start()
        self._watch_thread.start()

    def play(self) -> None:
        if not self.is_loaded():
            logger.warning('video not loaded')
            return
        if self._play_thread is not None:
            logger.warning('video already playing')
            return

        self._play_thread = Thread(target=self._play)
        self._play_thread.start()

    def stop(self) -> None:
        """End the reader for good. One that loads or plays has its decoder ended here, so a read waiting on a
        decoder that stalled returns; its thread closes the pipe. One loaded and not played is closed on a thread
        of its own, as nothing else would and the caller must not wait for its decoder's end."""
        self.stop_event.set()
        self._waker.set()
        with self._load_lock:
            reading: bool = self._loading or self._play_thread is not None
            process = self.ffmpeg_process
            if not reading and self._close_thread is None:
                self._close_thread = Thread(target=self._close, name='StreamReader close')
                self._close_thread.start()
        if not reading:
            return
        if process is not None:
            self._ending.set()
            process.terminate()

    def wake(self) -> None:
        """A frame waiting for its moment looks at the schedule again: it was held, or goes on."""
        self._waker.set()

    def join(self) -> None:
        if self._load_thread is not None:
            self._load_thread.join()
            self._load_thread = None
        if self._play_thread is not None:
            self._play_thread.join()
            self._play_thread = None
        if self._close_thread is not None:
            self._close_thread.join()
        if self._watch_thread is not None:
            self._watch_thread.join()
            self._watch_thread = None
        self._waker.close()

    def _load(self) -> None:
        """The load's thread: the decoder started and its first frame read, so the play starts with it there."""
        opened: bool = False
        try:
            frames_in: io.FileIO = self._open()
            if self.end_frame is None or self.end_frame > self.start_frame:
                self._first = self._read_frame(frames_in)
                if self._first is None and not self._stream_ended():
                    raise RuntimeError('its decoder gave no frame')
            opened = True
        except Exception as e:
            if not self.stop_event.is_set():
                logger.error('Error loading %s: %s', self.video_file, e)
        with self._load_lock:
            self._loading = False
            self._loaded = opened and not self.stop_event.is_set()
            self._failed = not opened and not self.stop_event.is_set()
            loaded: bool = self._loaded
        if not loaded:
            self._close()

    def _open(self) -> io.FileIO:
        """Starts the decoder at the first frame; the pipe its frames come through."""
        info = probe(self.video_file)
        self.frame_width, self.frame_height, fps = info.width, info.height, info.fps
        if self.fps == 0.0:
            self.fps = fps
        seek: list[str] = ['-ss', seek_time(self.start_frame, fps)] if self.start_frame > 0 else []

        pix_fmt: str = decode_pix_fmt(self.pixel_format, self.nv12, self.color)
        self.channels = 3 if self.color and not self.nv12 else 1
        self.bytes_per_frame = frame_bytes(self.pixel_format, self.frame_width, self.frame_height, self.nv12, self.color)

        args: list[str] = ['-nostdin', *seek, *hwaccel_args(self.decoder, self._on_chip), '-i', self.video_file,
                           '-map', '0:v:0', *(['-vf', DOWNLOAD_FILTER] if self._on_chip else []),
                           # Each frame once: a constant rate repeats the first after a seek. On the file's own clock:
                           # half a frame early, the stamps collide on one of 1 / fps
                           '-fps_mode', 'passthrough', '-enc_time_base', 'demux',
                           '-f', 'rawvideo', '-pix_fmt', pix_fmt, 'pipe:1']
        frames_in, write_fd = big_pipe()
        try:
            ffmpeg_process: subprocess.Popen = popen(args, subprocess.DEVNULL, write_fd)
        except OSError:
            frames_in.close()
            raise
        finally:
            os.close(write_fd)      # the child has its own copy; ours must close for the read to reach the end
        ErrorReader(ffmpeg_process, lambda line: self._log_error(self.video_file, line), name='StreamReader errors')
        with self._load_lock:
            self.ffmpeg_process = ffmpeg_process
            self._frames_in = frames_in
        if self.stop_event.is_set():
            self._ending.set()
            ffmpeg_process.terminate()      # stopped before the process was there to end
        return frames_in

    def _stream_ended(self) -> bool:
        """Whether the decoder, whose pipe reached its end without a frame, ended well: its range starts past the
        stream's end."""
        process = self.ffmpeg_process
        assert process is not None
        return process.wait(timeout=CLOSE_TIMEOUT) == 0

    def _read_frame(self, frames_in: io.FileIO) -> np.ndarray | None:
        """The decoder's next frame; None at the stream's end, or when `stop` ended the decoder."""
        # A bytearray, not bytes: an array over bytes is read-only, and torch warns on it
        in_bytes = bytearray(self.bytes_per_frame)
        self._reading.set()
        self._read_progress.set()
        try:
            if read_exactly(frames_in, memoryview(in_bytes)) < len(in_bytes):
                return None
        finally:
            self._reading.clear()
            self._read_progress.set()
        if self.pixel_format == PixelFormat.GRAY12:
            return p012_to_gray12(in_bytes, self.frame_width, self.frame_height)
        if self.pixel_format == PixelFormat.GRAY:
            return np.frombuffer(in_bytes, np.uint8, self.frame_width * self.frame_height).reshape([self.frame_height, self.frame_width])
        if self.nv12:
            return np.frombuffer(in_bytes, np.uint8).reshape([self.frame_height * 3 // 2, self.frame_width])
        if self.channels == 3:
            return np.frombuffer(in_bytes, np.uint8).reshape([self.frame_height, self.frame_width, 3])
        return np.frombuffer(in_bytes, np.uint8).reshape([self.frame_height, self.frame_width])

    def _log_error(self, video_file: str, line: bytes) -> None:
        """One of ffmpeg's error lines, logged unless the reader ends its decoder (an ended decoder may say so)."""
        if not self._ending.is_set():
            logger.error('Decoder of %s: %s', video_file, line.decode(errors='replace').strip())

    def _watch(self) -> None:
        """Logs, once per stall, a read that waited `STALL_SECONDS` for its frame: a decoder that hangs gives no frame
        and no error."""
        logged: bool = False
        while not self._closed.is_set():
            if self._read_progress.wait(STALL_SECONDS):
                self._read_progress.clear()
                logged = False
            elif self._reading.is_set() and not logged and not self.stop_event.is_set():
                logger.error('Decoder of %s gave no frame for %.0f s: %s decode, %s', self.video_file, STALL_SECONDS,
                             self.decoder.value, ' '.join(hwaccel_args(self.decoder, self._on_chip)) or 'software')
                logged = True

    def _close(self) -> None:
        """End the decoder: the pipe is closed first, so a decoder blocked writing into it ends on `terminate` too;
        one that has not ended after `CLOSE_TIMEOUT` s is killed."""
        with self._load_lock:
            process, self.ffmpeg_process = self.ffmpeg_process, None
            frames_in, self._frames_in = self._frames_in, None
        self._ending.set()
        self._closed.set()
        self._read_progress.set()
        if frames_in is not None:
            frames_in.close()
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=CLOSE_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.warning('Decoder of %s did not end on terminate, killed', self.video_file)
                process.kill()
                process.wait()

    def _play(self) -> None:
        try:
            self._play_frames()
        except Exception as e:
            logger.error('Reader of %s failed: %s', self.video_file, e)
        finally:
            self._close()

    def _wait_moment(self, schedule: FrameSchedule, frame_id: int, due: float) -> float | None:
        """Waits for a frame's moment as `schedule` has it when the wait ends: another reader's catch-up may move it
        meanwhile, and while the schedule is held the frame waits for `wake`. The moment it goes out at; None when the
        reader is stopped while it waits."""
        while True:
            self._waker.wait(None if schedule.held(self.cam_id, frame_id) else due)
            if self.stop_event.is_set():
                return None
            if schedule.held(self.cam_id, frame_id):
                continue
            moved: float | None = schedule.moment(self.cam_id, frame_id)
            if moved is None or moved <= time.perf_counter():
                return due if moved is None else max(due, moved)
            due = moved

    def _play_frames(self) -> None:
        frames_in = self._frames_in
        if self.ffmpeg_process is None or frames_in is None:
            logger.warning('video not loaded')
            return
        frame_interval: float = 1.0 / self.fps
        first, self._first = self._first, None

        end_frame: int | None = self.end_frame
        frame_count: int = self.start_frame     # the decoder starts there: `_load` seeks

        # Absolute schedule on perf_counter (the light clock's pattern): per-iteration sleeps on
        # the coarse wall clock quantize every frame by up to ~16 ms and let errors accumulate.
        next_time: float = time.perf_counter()
        while not self.stop_event.is_set():
            if end_frame is not None and frame_count >= end_frame:
                break
            try:
                frame: np.ndarray | None = first if first is not None else self._read_frame(frames_in)
            except (OSError, ValueError) as e:
                if not self.stop_event.is_set():
                    logger.error('Error reading frame: %s', e)
                break
            if frame is None:
                break       # the stream's end, or its decoder ended by `stop`
            first = None

            due: float | None = self.schedule.moment(self.cam_id, frame_count) if self.schedule is not None else None
            if due is not None and self.schedule is not None:
                now: float = time.perf_counter()
                if now - due > frame_interval:
                    due = self.schedule.catch_up(self.cam_id, frame_count, now)     # behind: every reader comes later, together
                due = self._wait_moment(self.schedule, frame_count, max(due, next_time))    # never before the frame before it
                if due is None:
                    break               # stopped while it waited
                next_time = due

            try:
                self.frame_callback(self.cam_id, self.frame_type, frame, self.chunk_id, frame_count)
            except Exception as e:
                logger.error('Frame callback failed on frame %d of %s: %s', frame_count, self.video_file, e)
            frame_count += 1

            if due is not None:
                continue
            next_time += frame_interval
            remaining: float = next_time - time.perf_counter()
            if remaining > 0:
                self._waker.wait(next_time)
            elif -remaining > frame_interval:
                next_time = time.perf_counter()   # resync after a stall rather than bursting catch-up frames
