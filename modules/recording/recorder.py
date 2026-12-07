"""Records every camera's captures to chunked files: one ffmpeg stream per camera and picture track, and one jsonl per
camera and line track, as the producers' track headers name them (`TrackHeader`), files named `<cam>_<track>_<chunk>` in a
folder named after the start time, written to a temp folder and, when a chunk ends, merged into one `<cam>_<chunk>.mkv` per
camera (`chunk.merge_chunk`), or with `Container.MP4` kept as the one picture track's `<cam>_<track>_<chunk>.mp4` with
the line tracks beside it. Recording only moves named pictures and lines: each producer's `TrackCodec` encodes its
samples, on this recorder's thread.

The samples of one capture are brought together by a `RecordingJoin`, on its own thread, which this recorder's thread
starts and stops; a completing picture track whose sample never came is written as an empty picture of its format, the
camera's last one zeroed. What waits for the encoders, queued here and in the writers, is bounded in bytes (`HELD`);
beyond it a capture is dropped whole, before any part of it is written, so every track of a chunk holds the same
captures; so is a capture whose encode fails, counted and logged once a recording. A recorder given `ChunkSettings` cuts
its recording into chunks; without them it writes one chunk from start to stop. A split cuts every camera's chunk at one
capture time, all in one pass: a camera holds its first capture after it until every camera holds one, or for at most
`SPLIT_WAIT`, and goes on in the new chunk with it; a stop drops a split still waiting, so every camera ends at the same
chunk. The recorder's thread fires its own `split` every `split_seconds` of a recording, counted from its start, so the
chunks do not drift; a `split` shared to another recorder splits that one with it. Another recorder of the session hears
the folder of a recording that started, each cut's capture time once it is made, and the stop (`add_start_callback`,
`add_cut_callback`, `add_stop_callback`), on this recorder's thread. On stop no completing sample is taken any more, and
the captures still waiting are settled by the samples that still come, for at most `STOP_WAIT`. What a capture went
without was lost upstream and is not counted here, but for what the join says nothing upstream counts: a silent track
or one waited for past `KEPT`, counted by track, and each track going silent and back, logged. Every picture track shares `keyframe_interval`, so they seek
together."""

import logging
from threading import Thread, Lock, Event
from pathlib import Path
import time
from enum import Enum, auto
from queue import Queue, Empty
from collections.abc import Sequence
from typing import Any, Callable, TextIO

import numpy as np

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Broadcast, DropWarning, Waker
from modules.video import ClipCodec, Fidelity, Hardware, StreamWriter

from .chunk import CAPTURES, LINE_SUFFIX, PICTURE_SUFFIX, ChunkInfo, Container, capture_line, finish_unmerged, header_line, \
    info_line, keep_chunk, make_chunk_name, make_folder_name, make_track_name, merge_chunk, sample_line
from .recording_join import KEPT, RecordedCapture, RecordingJoin
from .track import CaptureRole, LineSample, Picture, Sample, TrackCodec, TrackHeader, TrackKind

logger = logging.getLogger(__name__)


class RecorderSettings(BaseSettings):
    enabled:            Field[bool]             = Field(True, block=True, description="Enable video recording")
    recording:          Field[bool]             = Field(False, access=Field.DISPLAY, description="Whether a recording runs")
    name:               Field[str]              = Field("", widget=Widget.input, description="Recording name")
    start:              Field[bool]             = Field(False, widget=Widget.button, description="Start recording")
    stop:               Field[bool]             = Field(False, widget=Widget.button, description="Stop recording")
    join_queued:        Field[int]              = Field(0, access=Field.DISPLAY, description="Items waiting in the join's inbox")
    silent_tracks:      Field[str]              = Field("", access=Field.DISPLAY, description="Tracks that send nothing, per camera")

    video_codec:        Field[ClipCodec]        = Field(ClipCodec.H264, access=Field.INIT, block=True, description="The codec of a picture that is only looked at")
    video_quality:      Field[int]              = Field(0, min=0, max=51, access=Field.INIT, description="Its constant quality, lower is better (0 = encoder default)")
    keyframe_interval:  Field[int]              = Field(0, access=Field.INIT, description="Keyframe interval in frames (0 = encoder default, 1 = every frame)")
    container:          Field[Container]        = Field(Container.MKV, access=Field.INIT, description="Chunk file: mkv of every track, or mp4 of one picture track with the lines beside")
    video_encoder:      Field[Hardware]         = Field(Hardware.iGPU, access=Field.INIT, description="The chip every picture track is encoded on")
    fps:                Field[float]            = Field(30.0, access=Field.INIT, description="Camera frame rate (fps)")
    temp_path:          Field[str]              = Field("temp", access=Field.INIT, description="Temporary files directory")
    output_path:        Field[str]              = Field("recordings", access=Field.INIT, description="Video recordings directory")


class ChunkSettings(BaseSettings):
    """A recording cut into chunks: their length and the button that cuts one now. An app declares it with its
    recorder's settings only when its recordings are chunked, and hands it to the `Recorder`."""
    split:              Field[bool]             = Field(False, widget=Widget.button, description="Split chunk")
    split_seconds:      Field[float]            = Field(60, min=1, max=60, widget=Widget.number, description="Length of a chunk (s)")


STOP_WAIT: float = 1.0          # s a stopping recording waits for the parts its last captures wait for
PASS: float = 0.01              # s the recorder's thread waits at most between passes, without a wake
SPLIT_WAIT: float = 1.0         # s the cameras wait for each other at a split, before every camera is cut anyway
HELD: int = 1 << 30             # bytes waiting for the encoders, queued here and in the writers: 1 GB
QUEUED_PER_TRACK: int = 1       # the samples of one capture in the join's inbox, per track


def _latency(arrival: float | None, timestamp: float) -> float | None:
    return arrival - timestamp if arrival is not None else None


class RecState(Enum):
    IDLE =  auto()
    START = auto()
    REC =   auto()
    STOP =  auto()

class Recorder(Thread):
    def __init__(self, settings: RecorderSettings, num_cams: int, codecs: Sequence[TrackCodec], data_path: str = "",
                 chunks: ChunkSettings | None = None) -> None:
        """``codecs``: the producers the app built, whose tracks every camera records, the first that completes a capture
        making it. ``chunks``: the recording is cut into chunks by them; None, one chunk from start to stop. Raises
        ValueError for two tracks of one name, and where the recorder's chip has no encoder for a picture track."""
        super().__init__()
        self.chunk_settings: ChunkSettings | None = chunks
        self.temp_path: Path = Path(settings.temp_path)
        self.data_path: str = data_path

        self.settings: RecorderSettings = settings
        self.num_cams: int = num_cams
        self.container: Container = settings.container

        self.codecs: dict[str, TrackCodec] = {}         # each track's producer
        headers: list[TrackHeader] = []
        for codec in codecs:
            for header in codec.headers:
                if header.name in self.codecs or header.name == CAPTURES:
                    raise ValueError(f'two tracks are named {header.name}')
                self.codecs[header.name] = codec
                headers.append(header)
        pictures: list[TrackHeader] = [header for header in headers if header.kind == TrackKind.PICTURE]
        if self.container == Container.MP4 and len(pictures) > 1:
            logger.warning("An mp4 chunk holds one picture track: recording %s, not %s", pictures[0].name,
                           ', '.join(header.name for header in pictures[1:]))
            headers = [header for header in headers if header.kind == TrackKind.LINE or header is pictures[0]]
            pictures = pictures[:1]
        self.headers: list[TrackHeader] = headers
        self.pictures: list[TrackHeader] = pictures
        self.lines: list[TrackHeader] = [header for header in headers if header.kind == TrackKind.LINE]
        self.roles: dict[str, CaptureRole] = {header.name: header.role for header in headers}
        self.anchor: str = next(header.name for header in headers if header.role == CaptureRole.COMPLETES)
        self.writers: dict[int, dict[str, StreamWriter]] = {}
        self.frames: dict[int, Queue[RecordedCapture]] = {}
        self._held_lock: Lock = Lock()
        self._queued_bytes: int = 0                     # what the queues here hold
        self._drop_warning: DropWarning = DropWarning('Recorder captures')
        self._queue_warned: bool = False                # the join's inbox was warned of, this recording
        self._join_queued: int = 0                      # the join's inbox as last shown on the panel
        self._fault_logged: bool = False                # an encode that failed was logged, this recording
        self._unmerged: Thread | None = None            # what a crash left, merged beside the recording
        self.recording_join: RecordingJoin = RecordingJoin(headers)
        self.recording_join.add_capture_callback(self._on_capture)
        self.recording_join.add_missing_callback(self._on_missing)
        self.recording_join.add_silence_callback(self._on_silence)
        self._silent_lock: Lock = Lock()
        self._silent: dict[int, set[str]] = {}          # each camera's silent tracks: the join's thread writes, this one shows
        self._silent_shown: str = ''                    # as last shown on the panel
        self._missing_warnings: dict[str, DropWarning] = {header.name: DropWarning('Recorder captures', f'without {header.name}')
                                                          for header in headers}    # the captures that went without a track
        self.files: dict[int, dict[str, TextIO]] = {}   # each camera's line tracks' files, `captures` among them
        self.captures: dict[int, int] = {}              # the captures of each camera's chunk so far
        self._last: dict[int, dict[str, Picture]] = {}  # each camera's last picture of each track: an empty one's pattern
        self._infos: dict[int, dict[str, dict[str, Any]]] = {}  # and its fixed info
        self.chunks: dict[int, int] = {}                # each camera's chunk
        self.folder_path: Path | None = None
        self._name: str = ''                            # the name the recording that starts takes for its folder

        for c in range(num_cams):
            self.frames[c] = Queue()
            self.writers[c] = {header.name: self._writer(header) for header in pictures}

        if len(pictures) > 1 and settings.keyframe_interval <= 0:
            logger.warning("keyframe_interval 0 with %d picture tracks: each encoder picks its own keyframes, so seeking will show "
                           "the wrong pictures together", len(pictures))

        # A picture track's file: the chunk itself in an mp4, an mkv merged into the chunk's otherwise; a raw stream
        # has no timestamps, and the merge refuses it.
        self.suffix: str = Container.MP4.value if self.container == Container.MP4 else PICTURE_SUFFIX
        self.split_requested = Event()
        self._split_at: float | None = None             # the capture time the chunks are cut after, while a split goes on
        self._held: dict[int, RecordedCapture] = {}     # each camera's first capture after it, until the cut
        self._split_request_time: float = float('-inf')
        self._newest: dict[int, float] = {}             # each camera's newest capture handed in
        self._split_deadline: float = 0.0
        self._chunk_start: float = 0.0                  # when the chunk the timer counts began
        self.merges: list[Thread] = []
        self._start_callbacks: Broadcast[[Path]] = Broadcast(name='Recorder start')
        self._cut_callbacks: Broadcast[[float]] = Broadcast(name='Recorder cut')
        self._stop_callbacks: Broadcast[[]] = Broadcast(name='Recorder stop')

        self.state: RecState = RecState.IDLE
        self.state_lock = Lock()
        self.stop_event = Event()
        self._waker: Waker = Waker()        # set by a settings callback, a capture and stop

        self.settings.bind(RecorderSettings.start, self._on_start)
        self.settings.bind(RecorderSettings.stop, self._on_stop)
        self.settings.bind(RecorderSettings.enabled, self._on_enabled)
        if self.chunk_settings is not None:
            self.chunk_settings.bind(ChunkSettings.split, self._on_split)

    def stop(self) -> None:
        self.stop_event.set()
        self._waker.set()
        self.join()
        self.settings.unbind(RecorderSettings.start, self._on_start)
        self.settings.unbind(RecorderSettings.stop, self._on_stop)
        self.settings.unbind(RecorderSettings.enabled, self._on_enabled)
        if self.chunk_settings is not None:
            self.chunk_settings.unbind(ChunkSettings.split, self._on_split)
        self._waker.close()

    def run(self) -> None:
        self._set_state(RecState.IDLE)
        self.recording_join.start()

        while not self.stop_event.is_set():
            try:
                if self._get_state() == RecState.STOP:
                    self._close_recording()
                    self._set_state(RecState.IDLE)
                if self._get_state() == RecState.REC:
                    self._update_recording()
                if self._get_state() == RecState.START:
                    self._begin()
            except Exception:
                logger.exception("Recorder error")

            wake: float = time.perf_counter() + PASS
            if self._get_state() == RecState.REC and self.chunk_settings is not None:
                wake = min(wake, self._chunk_start + self.chunk_settings.split_seconds)
            self._waker.wait(wake)

        if self._get_state() in (RecState.REC, RecState.STOP):
            self._set_state(RecState.STOP)
            self._close_recording()
        self.recording_join.stop()
        self._set_state(RecState.IDLE)

    def _begin(self) -> None:
        """Start a recording; one that fails to start is given up once, and says why."""
        try:
            self._open_recording()
        except Exception:
            logger.exception("Recording could not start")
            for writers in self.writers.values():
                for writer in writers.values():
                    writer.stop()
            self._close_files()
            self._set_state(RecState.IDLE)
            self.settings.recording = False
            return
        self._start_callbacks(self.output_folder_path)
        self._chunk_start = time.perf_counter()
        self._set_state(RecState.REC)

    def _writer(self, header: TrackHeader) -> StreamWriter:
        """A picture track's writer on the recorder's chip: at the producer's quality for a lossy one, at the
        recorder's codec and quality for one that is only looked at."""
        assert header.pixel_format is not None and header.fidelity is not None
        settings: RecorderSettings = self.settings
        quality: int = header.quality if header.fidelity == Fidelity.LOSSY else settings.video_quality
        return StreamWriter(header.pixel_format, header.fidelity, settings.video_encoder, settings.keyframe_interval, quality,
                            settings.video_codec)

    def _picture_path(self, cam_id: int, track: str, chunk_index: int) -> Path:
        assert self.folder_path is not None
        return self.folder_path / make_track_name(cam_id, track, chunk_index, self.suffix)

    def _line_path(self, cam_id: int, track: str, chunk_index: int) -> Path:
        assert self.folder_path is not None
        return self.folder_path / make_track_name(cam_id, track, chunk_index, LINE_SUFFIX)

    def _open_files(self, cam_id: int) -> None:
        """A camera's line tracks' files of its chunk, each with its header; `captures` gets its info with its first
        capture."""
        chunk: int = self.chunks[cam_id]
        files: dict[str, TextIO] = {CAPTURES: self._line_path(cam_id, CAPTURES, chunk).open('w', encoding='utf-8')}
        for header in self.lines:
            files[header.name] = self._line_path(cam_id, header.name, chunk).open('w', encoding='utf-8')
            files[header.name].write(header_line(header))
        self.files[cam_id] = files
        self.captures[cam_id] = 0

    def _close_files(self, cam_id: int | None = None) -> None:
        for c in [cam_id] if cam_id is not None else list(self.files):
            for file in self.files.pop(c, {}).values():
                file.close()

    def _open_recording(self) -> None:
        output_path: Path = Path(self.data_path) / self.settings.output_path
        if self._unmerged is None or not self._unmerged.is_alive():        # what a crash left, beside the recording
            left: list[Path] = [entry for entry in self.temp_path.iterdir() if entry.is_dir()] if self.temp_path.is_dir() else []
            self._unmerged = Thread(target=finish_unmerged, args=(left, output_path, self.container), daemon=True,
                                    name='RecorderUnmerged')
            self._unmerged.start()

        self.folder_name = make_folder_name(self._name, output_path)
        self.folder_path = self.temp_path / self.folder_name
        self.folder_path.mkdir(parents=True, exist_ok=True)

        self.output_folder_path = output_path / self.folder_name
        self.output_folder_path.mkdir(parents=True, exist_ok=True)

        self.recording_join.reset()
        for queue in self.frames.values():          # a capture that came after the last recording's last write
            while True:
                try:
                    queue.get_nowait()
                except Empty:
                    break
        with self._held_lock:
            self._queued_bytes = 0
            self._newest.clear()
        self._queue_warned = False
        self._fault_logged = False
        with self._silent_lock:
            self._silent.clear()
        self._split_at = None
        self._held.clear()
        self.split_requested.clear()
        for c in range(self.num_cams):
            self.chunks[c] = 0
            self._last[c] = {}
            self._infos[c] = {}
            for name, writer in self.writers[c].items():
                writer.start(str(self._picture_path(c, name, 0)), self.settings.fps)
            self._open_files(c)

        logger.info("Recorder started to %s", self.output_folder_path)

    def _close_recording(self) -> None:
        """No completing sample is taken any more; the captures waiting are settled by the samples that still come,
        for at most `STOP_WAIT`, which only a track that stopped with the recording runs out. A split still waiting
        is dropped: every camera's held capture goes into its current chunk, before its queue."""
        self.split_requested.clear()
        self._split_at = None
        for c, capture in sorted(self._held.items()):
            self._write_capture(c, capture)
        self._held.clear()
        deadline: float = time.perf_counter() + STOP_WAIT
        while self.recording_join.waiting and time.perf_counter() < deadline:
            self._write_queued()
            self._waker.wait(min(deadline, time.perf_counter() + PASS))
        self.recording_join.flush()
        self._write_queued()
        self._stop_callbacks()
        for writers in self.writers.values():
            for writer in writers.values():
                writer.stop()

        self._close_files()
        for c in range(self.num_cams):
            self._finish_chunk(c, self.chunks.get(c, 0))
        for merge in self.merges:
            merge.join()
        self.merges.clear()
        if self._unmerged is not None:
            self._unmerged.join()
        self._remove_temp_folder()
        self._update_counts()
        logger.info("Recorder stopped")

    def _split_camera(self, cam_id: int) -> None:
        """Cut a camera's chunk, on the recorder's thread, between its captures: its tracks go on in the next chunk
        together."""
        old_chunk: int = self.chunks[cam_id]
        self.chunks[cam_id] = old_chunk + 1
        for name, writer in self.writers[cam_id].items():
            writer.split(str(self._picture_path(cam_id, name, old_chunk + 1)), self.settings.fps)
        self._close_files(cam_id)
        self._open_files(cam_id)
        self._finish_chunk(cam_id, old_chunk)

    def _finish_chunk(self, cam_id: int, chunk_index: int) -> None:
        if self.folder_path is None:
            return
        merge = Thread(target=self._merge_chunk, args=(cam_id, chunk_index))     # the next chunk must not wait for it
        merge.start()
        self.merges.append(merge)

    def _merge_chunk(self, cam_id: int, chunk_index: int) -> None:
        """A chunk's thread: its parts into the chunk file; a failure is logged, and its parts stay."""
        try:
            self._merge_parts(cam_id, chunk_index)
        except Exception:
            logger.exception("Chunk %d of camera %d not merged", chunk_index, cam_id)

    def _merge_parts(self, cam_id: int, chunk_index: int) -> None:
        pictures: list[tuple[str, Path]] = [(header.name, self._picture_path(cam_id, header.name, chunk_index)) for header in self.pictures]
        lines: list[tuple[str, Path]] = [(name, self._line_path(cam_id, name, chunk_index))
                                         for name in (CAPTURES, *(header.name for header in self.lines))]
        if not all(path.exists() for _, path in pictures) or self.captures_written(lines[0][1]) == 0:
            for _, part in (*pictures, *lines):
                part.unlink(missing_ok=True)    # a chunk that never got a capture
            return
        if self.container == Container.MP4:
            keep_chunk(pictures[0][1], [path for _, path in lines], self.output_folder_path)
            return
        merge_chunk(pictures, lines, self.output_folder_path / make_chunk_name(cam_id, chunk_index))

    @staticmethod
    def captures_written(path: Path) -> int:
        """The captures in a camera's `captures` file of a chunk; 0 for none or no file."""
        try:
            with path.open(encoding='utf-8') as file:
                return max(0, sum(1 for _ in file) - 1)
        except OSError:
            return 0

    def _remove_temp_folder(self) -> None:
        if self.folder_path is not None and self.folder_path.exists():
            try:
                self.folder_path.rmdir()
            except OSError:
                logger.warning("Temp folder not empty, leaving: %s", self.folder_path)

    def _update_recording(self) -> None:
        chunks: ChunkSettings | None = self.chunk_settings
        if chunks is not None and time.perf_counter() >= self._chunk_start + chunks.split_seconds:
            self._chunk_start += chunks.split_seconds   # from the deadline, so the chunks do not drift
            ChunkSettings.split.fire(chunks)
        if self.split_requested.is_set() and self._split_at is None:     # cut after the newest frame come when asked
            self.split_requested.clear()
            self._split_at = self._split_request_time
            self._split_deadline = time.perf_counter() + SPLIT_WAIT
        self._write_queued()
        if self._split_at is not None and time.perf_counter() > self._split_deadline:
            self._cut()                 # a camera with no capture after the split time is cut too
            self._write_queued()
        self._update_counts()
        failed: list[str] = [w.output_file for writers in self.writers.values() for w in writers.values() if w.failed]
        if failed:
            logger.error("Recording ended: the encoder of %s died", ', '.join(failed))
            self._on_stop()

    def _update_counts(self) -> None:
        """The drops warned of, and the join's inbox and the silent tracks to the panel when they change; a warning, once
        a recording, when the inbox holds more than a `KEPT` window of every camera's items."""
        now: float = time.perf_counter()
        self._drop_warning.warn(now)
        for warning in self._missing_warnings.values():
            warning.warn(now)
        shown: str = self.silent_text()
        if shown != self._silent_shown:
            self._silent_shown = shown
            self.settings.silent_tracks = shown
        queued: int = self.recording_join.queued
        if self._join_queued != queued:
            self._join_queued = queued
            self.settings.join_queued = queued
        limit: int = QUEUED_PER_TRACK * len(self.headers) * KEPT * self.num_cams
        if queued > limit and not self._queue_warned:
            self._queue_warned = True
            logger.warning("Recorder: %d items wait in the join's inbox, past %d: the join falls behind", queued, limit)

    def _write_queued(self) -> None:
        """Everything queued, on every pass: several picture tracks arrive per camera at the full frame rate, more
        than one capture per pass can keep up with. While a split waits, a camera's first capture after its time is held
        and its queue read no further; once every camera holds one, they are cut together."""
        self._take_queued()
        if self._split_at is not None and len(self._held) == self.num_cams:
            self._cut()
            self._take_queued()

    def _take_queued(self) -> None:
        """Every camera's queue written, up to a capture after a waiting split's time, which is held."""
        for c in range(self.num_cams):
            while c not in self._held:
                try:
                    capture: RecordedCapture = self.frames[c].get_nowait()
                except Empty:
                    break
                if self._split_at is not None and capture.timestamp > self._split_at:
                    self._held[c] = capture
                else:
                    self._write_capture(c, capture)

    def _cut(self) -> None:
        """Every camera's chunk cut in one pass, each held capture written into its new chunk: the split is done."""
        for c in range(self.num_cams):
            self._split_camera(c)
        cut: float | None = self._split_at
        self._split_at = None
        for c, capture in sorted(self._held.items()):
            self._write_capture(c, capture)
        self._held.clear()
        if cut is not None:
            self._cut_callbacks(cut)

    def _write_capture(self, cam_id: int, capture: RecordedCapture) -> None:
        """A capture into the camera's current chunk: each sample encoded by its producer, then every picture track,
        an empty one for a track whose sample never came, every line track that has a sample, and the capture's line with
        the latency of each picture that came;
        its bytes leave the bound. A capture whose encode fails, or that has no picture to fill one with, is dropped
        whole, counted, and logged once a recording."""
        with self._held_lock:
            self._queued_bytes -= capture.nbytes
        try:
            encoded, infos, latencies = self._encode(capture)
            pictures: dict[str, Picture] = {header.name: self._picture(cam_id, header.name, encoded) for header in self.pictures}
        except Exception as e:
            self._drop_warning.add()
            if not self._fault_logged:
                self._fault_logged = True
                logger.error("Recorder: camera %d's capture at %.3f is dropped: %s", cam_id, capture.timestamp, e)
            return
        self._infos[cam_id] |= infos
        files: dict[str, TextIO] | None = self.files.get(cam_id)
        count: int = self.captures.get(cam_id, 0)
        if files is not None and count == 0:
            headers = tuple(header.with_info(self._infos[cam_id].get(header.name, {})) for header in self.pictures)
            files[CAPTURES].write(info_line(ChunkInfo(self.settings.fps, headers)))
        for name, picture in pictures.items():
            self._last[cam_id][name] = picture
            self.writers[cam_id][name].submit_frame(picture.image, picture.nv12)
        if files is None:
            return
        for header in self.lines:
            if header.name in encoded:
                files[header.name].write(sample_line(LineSample(capture.timestamp, latencies[header.name], encoded[header.name])))
        came: dict[str, float | None] = {header.name: latencies[header.name] for header in self.pictures
                                         if isinstance(encoded.get(header.name), Picture)}
        files[CAPTURES].write(capture_line(count, capture.timestamp, came))
        self.captures[cam_id] = count + 1

    def _encode(self, capture: RecordedCapture) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, float | None]]:
        """Each of the capture's samples through its producer: the pictures and lines by track, the fixed info of its
        picture tracks, and each track's latency."""
        encoded: dict[str, Any] = {}
        infos: dict[str, dict[str, Any]] = {}
        latencies: dict[str, float | None] = {}
        for sample in capture.unique:
            codec: TrackCodec = self.codecs[sample.tracks[0]]
            encoded |= codec.encode(sample)
            infos |= codec.info(sample)
            latency: float | None = sample.arrival - sample.timestamp if sample.arrival is not None else None
            latencies |= {name: latency for name in sample.tracks}
        return encoded, infos, latencies

    def _picture(self, cam_id: int, name: str, encoded: dict[str, Any]) -> Picture:
        """A track's picture of the capture; one whose sample never came is the camera's last of it, zeroed."""
        picture: Any = encoded.get(name)
        if isinstance(picture, Picture):
            return picture
        last: Picture | None = self._last[cam_id].get(name)
        if last is None:
            raise ValueError(f'no {name} picture to fill a missing one with')
        return Picture(np.zeros_like(last.image), last.nv12)

    def _get_state(self) -> RecState:
        with self.state_lock:
            return self.state

    def _set_state(self, state: RecState) -> None:
        with self.state_lock:
            if state == RecState.START and self.state != RecState.IDLE:
                return
            if  state != RecState.IDLE and self.state == RecState.STOP:
                return

            self.state = state

    # EXTERNAL METHODS
    def submit(self, codec: TrackCodec, item: Any) -> None:
        """A producer's item, on its thread, as its samples, to the join: one that completes a capture while recording,
        one that follows it while recording and while it stops, the captures waiting then settled by those of the
        captures after it. A track the recorder does not record is let go."""
        state: RecState = self._get_state()
        if state not in (RecState.REC, RecState.STOP):
            return
        for sample in codec.samples(item):
            roles: list[CaptureRole] = [self.roles[track] for track in sample.tracks if track in self.roles]
            if not roles or (CaptureRole.COMPLETES in roles and state != RecState.REC):
                continue
            if self.anchor in sample.tracks:
                with self._held_lock:
                    self._newest[sample.cam_id] = max(sample.timestamp, self._newest.get(sample.cam_id, float('-inf')))
            self.recording_join.submit(sample)

    def add_start_callback(self, callback: Callable[[Path], None]) -> None:
        """Called with a recording's folder once it has started, before its first frame is taken."""
        self._start_callbacks.add_callback(callback)

    def add_cut_callback(self, callback: Callable[[float], None]) -> None:
        """Called with a cut's capture time once every camera's chunk is cut after it."""
        self._cut_callbacks.add_callback(callback)

    def add_stop_callback(self, callback: Callable[[], None]) -> None:
        """Called when a recording has taken its last capture."""
        self._stop_callbacks.add_callback(callback)

    def silent_text(self) -> str:
        """Each camera's silent tracks, as the panel shows them: "0: confidence, depth; 1: poses"; empty for none."""
        with self._silent_lock:
            return '; '.join(f'{cam_id}: {", ".join(sorted(tracks))}' for cam_id, tracks in sorted(self._silent.items()) if tracks)

    def _on_missing(self, _cam_id: int, track: str) -> None:
        """A capture the join gave out without a track, or let go for one, that nothing upstream counts."""
        self._missing_warnings[track].add()

    def _on_silence(self, cam_id: int, track: str, silent: bool) -> None:
        """A track of a camera that went silent, or sends again."""
        with self._silent_lock:
            tracks: set[str] = self._silent.setdefault(cam_id, set())
            if silent:
                tracks.add(track)
            else:
                tracks.discard(track)
        if silent:
            logger.warning("Recorder: camera %d sends no %s, recording without it", cam_id, track)
        else:
            logger.info("Recorder: camera %d sends %s again", cam_id, track)

    def _on_capture(self, capture: RecordedCapture) -> None:
        """A capture the join sent out, to the queue for the recorder's thread; dropped whole, and counted, while what
        waits for the encoders, here and in the writers, holds more than `HELD`."""
        writers: int = sum(w.queued_bytes for ws in self.writers.values() for w in ws.values())
        with self._held_lock:
            if self._queued_bytes + writers + capture.nbytes > HELD:
                self._drop_warning.add()
                return
            self._queued_bytes += capture.nbytes
        self.frames[capture.cam_id].put(capture)
        self._waker.set()

    def start_recording(self, name: str = '') -> None:
        """Start a recording in a folder named after `name`, as the start button does with the settings' name; the
        recorder's thread opens it at its next pass."""
        if self.settings.enabled and self._get_state() == RecState.IDLE:
            self._name = name
            self._set_state(RecState.START)
            self.settings.recording = True
            self._waker.set()

    def end_recording(self) -> None:
        """End the recording, as the stop button does; the recorder's thread closes it at its next pass."""
        if self._get_state() in (RecState.START, RecState.REC):
            self._set_state(RecState.STOP)
            self.settings.recording = False
            self._waker.set()

    # SETTINGS CALLBACKS
    def _on_enabled(self, value: bool) -> None:
        if not value:
            self.end_recording()

    def split_chunk(self) -> None:
        """Cut the chunks after the newest capture any camera handed in by now: what came before it ends its chunk."""
        if self._get_state() == RecState.REC:
            with self._held_lock:
                self._split_request_time = max(self._newest.values(), default=float('-inf'))
            self.split_requested.set()
            self._waker.set()

    def _on_start(self, _=None) -> None:
        self.start_recording(self.settings.name)

    def _on_stop(self, _=None) -> None:
        self.end_recording()

    def _on_split(self, _=None) -> None:
        self.split_chunk()
