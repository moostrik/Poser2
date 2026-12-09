"""A ClipWriter fed raw frames from a queue on its own thread: the writer of a recording's picture track, its file's video stream.

It writes every frame it is given, in order, as its pixel format says, in the encode that holds that format at its
fidelity (`picture_encode`), into a fragmented `.mp4`, which a crash leaves readable up to its last fragment, and says
how many bytes it holds (`queued_bytes`). An encoder that dies (an error, a full
disk) ends the writer: it says so once (`failed`), drops what is queued, and `stop` and `split` return instead of
waiting. Design: VIDEO.md."""

import logging
from threading import Event, Lock, Thread
from queue import Queue

import numpy as np

from ..clip_writer import ClipInput, ClipWriter
from ..hardware import ClipCodec, Hardware
from .picture_format import Fidelity, PixelFormat, gray12_to_p012, gray_to_nv12, picture_encode, picture_hardware

logger = logging.getLogger(__name__)

FRAGMENTED: list[str] = ['-movflags', '+frag_keyframe+empty_moov+default_base_moof']     # a fragment from each keyframe


class StreamWriter:
    def __init__(self, pixel_format: PixelFormat, fidelity: Fidelity, hardware: Hardware, keyframe_interval: int = 0,
                 quality: int = 0, codec: ClipCodec = ClipCodec.HEVC) -> None:
        """A picture of ``pixel_format`` at ``fidelity`` on ``hardware``, or on the CPU where its trial fails
        (`picture_hardware`): ``quality`` the producer's for a lossy picture, and ``codec`` the recorder's (a 12-bit
        picture is HEVC). Raises ValueError where ``hardware`` has no encoder that holds the picture."""
        self.output_file: str = ''
        self.fps: float = 30.0
        self.is_recording: Event = Event()
        self.is_receiving: Event = Event()
        self.frames: Queue[tuple[np.ndarray, bool] | None] = Queue()     # None: the end of the file
        self.thread: Thread | None = None
        self.pixel_format: PixelFormat = pixel_format
        self.hardware: Hardware = picture_hardware(pixel_format, fidelity, hardware, quality, codec)
        self.encode: list[str] = picture_encode(pixel_format, fidelity, self.hardware, quality, codec, keyframe_interval) + FRAGMENTED
        self._lock: Lock = Lock()
        self._queued_bytes: int = 0
        self._failed: Event = Event()

    @property
    def queued_bytes(self) -> int:
        """The bytes of the frames queued for the encoder."""
        with self._lock:
            return self._queued_bytes

    @property
    def failed(self) -> bool:
        """The encoder of the file being written died."""
        return self._failed.is_set()

    def start(self, output_file: str, fps: float) -> None:
        if self.is_recording.is_set():
            return
        self.fps = fps
        self.output_file = output_file
        self._failed.clear()
        self.is_recording.set()         # before the thread: a stop right after the start finds it recording
        self.is_receiving.set()
        self.thread = Thread(target=self._record, daemon=True, name='StreamWriter')
        self.thread.start()

    def stop(self) -> None:
        if not self.is_recording.is_set():
            return
        self.is_receiving.clear()
        self._finish()

    def split(self, output_file: str, fps: float) -> None:
        """Close this file and go on in `output_file`. What is queued goes into this file, so a
        caller that stops feeding first gets the same frames in every picture track's chunk."""
        if not self.is_recording.is_set():
            return
        self._finish()
        self.start(output_file, fps)

    def _finish(self) -> None:
        """End the file after what is queued: the end marker goes on the queue, and once the encoder has taken all of
        it, or dropped it as it died, its thread ends."""
        self.frames.put(None)
        self.frames.join()
        self.is_recording.clear()
        if self.thread is not None:
            self.thread.join()

    def submit_frame(self, frame: np.ndarray, nv12: bool = False) -> None:
        """Queue one frame of the writer's pixel format: a color one BGR (H, W, 3), gray (H, W), or with `nv12` packed
        NV12 (H * 3 / 2, W), which needs saying because it is 2-D too."""
        if not self.is_receiving.is_set():
            return
        with self._lock:
            self._queued_bytes += frame.nbytes
        self.frames.put((frame, nv12))

    def _record(self) -> None:
        writer: ClipWriter | None = None
        try:
            while True:
                item = self.frames.get()
                try:
                    if item is None:
                        break
                    frame, nv12 = item
                    with self._lock:
                        self._queued_bytes -= frame.nbytes
                    if writer is None:
                        writer = self._open(frame, nv12)
                    if self.pixel_format == PixelFormat.GRAY12:
                        writer.add(gray12_to_p012(frame))
                    elif self.pixel_format == PixelFormat.GRAY:
                        writer.add(gray_to_nv12(frame))
                    else:
                        writer.add(np.ascontiguousarray(frame, dtype=np.uint8))
                    if writer.failed:
                        raise OSError('the encoder died')
                finally:
                    self.frames.task_done()
        except Exception as e:
            self._failed.set()
            self.is_receiving.clear()
            logger.error('Encoder of %s ended: %s; the track is dropped from here', self.output_file, e)
        finally:
            if writer is not None:
                writer.close()
        if self._failed.is_set():
            self._clear()

    def _open(self, frame: np.ndarray, nv12: bool) -> ClipWriter:
        clip_input: ClipInput = (ClipInput.P012 if self.pixel_format == PixelFormat.GRAY12
                                 else ClipInput.NV12 if nv12 or self.pixel_format == PixelFormat.GRAY
                                 else ClipInput.GRAY if frame.ndim == 2 else ClipInput.BGR24)
        return ClipWriter(self.output_file, self.fps, self.encode, clip_input)

    def _clear(self) -> None:
        """Drop what is queued up to the end marker, each marked done, so `stop` and `split` do not wait on a dead
        encoder."""
        while True:
            item = self.frames.get()
            self.frames.task_done()
            if item is None:
                return
            with self._lock:
                self._queued_bytes -= item[0].nbytes
