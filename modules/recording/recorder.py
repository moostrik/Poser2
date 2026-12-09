"""Records every camera's captures, from start to stop: one ffmpeg stream per camera and picture track, and one `.csv` per
camera and line track, as the producers' track headers name them (`TrackHeader`), files named `<cam>_<track>_000` in a
folder named after the start time (`chunk`), written to a temp folder and, at stop, finished into the recording's folder
(`chunk.finish_chunk`). Recording only moves named pictures and rows: each producer's `TrackCodec`
encodes its samples, on this recorder's thread.

The samples of one capture are brought together by a `RecordingJoin`, on its own thread, which this recorder's thread
starts and stops; a completing picture track whose sample never came is written as an empty picture of its format, the
camera's last one zeroed. What waits for the encoders, queued here and in the writers, is bounded in bytes (`HELD`);
beyond it a capture is dropped whole, before any part of it is written, so every track holds the same captures; so is a
capture whose encode fails, counted and logged once a recording. Another part of the session hears the folder of a
recording that started and its stop (`add_start_callback`, `add_stop_callback`), on this recorder's thread. On stop no completing sample is taken any more, and
the captures still waiting are settled by the samples that still come, for at most `STOP_WAIT`. What a capture went
without was lost upstream and is not counted here, but for what the join says nothing upstream counts: a silent track
or one waited for past `KEPT`, counted by track, and each track going silent and back, logged."""

import logging
from threading import Thread, Lock, Event
from pathlib import Path
import time
from enum import Enum, auto
from queue import Queue, Empty
from collections.abc import Sequence
from typing import Any, Callable

import numpy as np

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Broadcast, DropWarning, Waker
from modules.video import ClipCodec, Fidelity, Hardware, StreamWriter

from .chunk import RESERVED, ChunkFiles, ChunkWriter, finish_chunk, finish_unfinished, make_folder_name
from .recording_join import KEPT, RecordedCapture, RecordingJoin
from .track import CaptureRole, Picture, Row, TrackCodec, TrackHeader, TrackKind

logger = logging.getLogger(__name__)


class RecorderSettings(BaseSettings):
    recording:          Field[bool]             = Field(False, access=Field.DISPLAY, block=True, description="Whether a recording runs")
    start:              Field[bool]             = Field(False, widget=Widget.button, description="Start recording")
    stop:               Field[bool]             = Field(False, widget=Widget.button, description="Stop recording")
    name:               Field[str]              = Field("", widget=Widget.input, description="Recording name")
    join_queued:        Field[int]              = Field(0, access=Field.DISPLAY, description="Items waiting in the join's inbox")
    silent_tracks:      Field[str]              = Field("", access=Field.DISPLAY, description="Tracks that send nothing, per camera")

    video_codec:        Field[ClipCodec]        = Field(ClipCodec.H264, access=Field.INIT, block=True, description="The codec of a lossy 8-bit picture")
    video_quality:      Field[int]              = Field(0, min=0, max=51, access=Field.INIT, description="Its constant quality, lower is better (0 = encoder default)")
    keyframe_interval:  Field[int]              = Field(0, access=Field.INIT, description="Keyframe interval in frames (0 = encoder default, 1 = every frame)")
    video_encoder:      Field[Hardware]         = Field(Hardware.iGPU, access=Field.INIT, description="The chip every picture track is encoded on")
    fps:                Field[float]            = Field(30.0, access=Field.INIT, description="Camera frame rate (fps)")
    temp_path:          Field[str]              = Field("temp", access=Field.INIT, description="Temporary files directory")
    output_path:        Field[str]              = Field("recordings", access=Field.INIT, description="Video recordings directory")


STOP_WAIT: float = 1.0          # s a stopping recording waits for the parts its last captures wait for
PASS: float = 0.01              # s the recorder's thread waits at most between passes, without a wake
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
    def __init__(self, settings: RecorderSettings, num_cams: int, codecs: Sequence[TrackCodec], data_path: str = "") -> None:
        """``codecs``: the producers the app built, whose tracks every camera records, the first that completes a capture
        making it. Raises ValueError for two tracks of one name, and where the recorder's chip has no encoder for a
        picture track."""
        super().__init__()
        self.temp_path: Path = Path(settings.temp_path)
        self.data_path: str = data_path

        self.settings: RecorderSettings = settings
        self.num_cams: int = num_cams

        self.codecs: dict[str, TrackCodec] = {}         # each track's producer
        headers: list[TrackHeader] = []
        for codec in codecs:
            for header in codec.headers:
                if header.name in self.codecs or header.name in RESERVED:
                    raise ValueError(f'two tracks are named {header.name}')
                self.codecs[header.name] = codec
                headers.append(header)
        pictures: list[TrackHeader] = [header for header in headers if header.kind == TrackKind.PICTURE]
        self.headers: list[TrackHeader] = headers
        self.pictures: list[TrackHeader] = pictures
        self.lines: list[TrackHeader] = [header for header in headers if header.kind == TrackKind.LINE]
        self.roles: dict[str, CaptureRole] = {header.name: header.role for header in headers}
        self.writers: dict[int, dict[str, StreamWriter]] = {}
        self.frames: dict[int, Queue[RecordedCapture]] = {}
        self._held_lock: Lock = Lock()
        self._queued_bytes: int = 0                     # what the queues here hold
        self._drop_warning: DropWarning = DropWarning('Recorder captures')
        self._queue_warned: bool = False                # the join's inbox was warned of, this recording
        self._join_queued: int = 0                      # the join's inbox as last shown on the panel
        self._fault_logged: bool = False                # an encode that failed was logged, this recording
        self._unfinished: Thread | None = None          # what a crash left, finished beside the recording
        self.recording_join: RecordingJoin = RecordingJoin(headers)
        self.recording_join.add_capture_callback(self._on_capture)
        self.recording_join.add_missing_callback(self._on_missing)
        self.recording_join.add_silence_callback(self._on_silence)
        self._silent_lock: Lock = Lock()
        self._silent: dict[int, set[str]] = {}          # each camera's silent tracks: the join's thread writes, this one shows
        self._silent_shown: str = ''                    # as last shown on the panel
        self._missing_warnings: dict[str, DropWarning] = {header.name: DropWarning('Recorder captures', f'without {header.name}')
                                                          for header in headers}    # the captures that went without a track
        self.rows: dict[int, ChunkWriter] = {}          # each camera's rows
        self._last: dict[int, dict[str, Picture]] = {}  # each camera's last picture of each track: an empty one's pattern
        self._infos: dict[int, dict[str, dict[str, Any]]] = {}  # and its fixed info
        self.folder_path: Path | None = None
        self._name: str = ''                            # the name the recording that starts takes for its folder

        for c in range(num_cams):
            self.frames[c] = Queue()
            self.writers[c] = {header.name: self._writer(header) for header in pictures}

        self.finishes: list[Thread] = []
        self._start_callbacks: Broadcast[[Path]] = Broadcast(name='Recorder start')
        self._stop_callbacks: Broadcast[[]] = Broadcast(name='Recorder stop')

        self.state: RecState = RecState.IDLE
        self.state_lock = Lock()
        self.stop_event = Event()
        self._waker: Waker = Waker()        # set by a settings callback, a capture and stop

        self.settings.bind(RecorderSettings.start, self._on_start)
        self.settings.bind(RecorderSettings.stop, self._on_stop)

    def stop(self) -> None:
        self.stop_event.set()
        self._waker.set()
        self.join()
        self.settings.unbind(RecorderSettings.start, self._on_start)
        self.settings.unbind(RecorderSettings.stop, self._on_stop)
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

            self._waker.wait(time.perf_counter() + PASS)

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
            self._close_rows()
            self._set_state(RecState.IDLE)
            self.settings.recording = False
            return
        self._start_callbacks(self.output_folder_path)
        self._set_state(RecState.REC)

    def _writer(self, header: TrackHeader) -> StreamWriter:
        """A picture track's writer on the recorder's chip: at the producer's quality for a lossy one, at the
        recorder's codec and quality for one that is only looked at."""
        assert header.pixel_format is not None and header.fidelity is not None
        settings: RecorderSettings = self.settings
        quality: int = header.quality if header.fidelity == Fidelity.LOSSY else settings.video_quality
        return StreamWriter(header.pixel_format, header.fidelity, settings.video_encoder, settings.keyframe_interval, quality,
                            settings.video_codec)

    def _files(self, cam_id: int) -> ChunkFiles:
        """A camera's files in the temp folder."""
        assert self.folder_path is not None
        return ChunkFiles(self.folder_path, cam_id, 0)

    def _open_rows(self, cam_id: int) -> None:
        """A camera's rows: the captures and each line track, each with its columns."""
        self.rows[cam_id] = ChunkWriter(self._files(cam_id), self.settings.fps, self.headers)

    def _close_rows(self, cam_id: int | None = None) -> None:
        for c in [cam_id] if cam_id is not None else list(self.rows):
            writer: ChunkWriter | None = self.rows.pop(c, None)
            if writer is not None:
                writer.close()

    def _open_recording(self) -> None:
        output_path: Path = Path(self.data_path) / self.settings.output_path
        if self._unfinished is None or not self._unfinished.is_alive():    # what a crash left, beside the recording
            left: list[Path] = [entry for entry in self.temp_path.iterdir() if entry.is_dir()] if self.temp_path.is_dir() else []
            self._unfinished = Thread(target=finish_unfinished, args=(left, output_path), daemon=True,
                                      name='RecorderUnfinished')
            self._unfinished.start()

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
        self._queue_warned = False
        self._fault_logged = False
        with self._silent_lock:
            self._silent.clear()
        for c in range(self.num_cams):
            self._last[c] = {}
            self._infos[c] = {}
            for name, writer in self.writers[c].items():
                writer.start(str(self._files(c).picture(name)), self.settings.fps)
            self._open_rows(c)

        logger.info("Recorder started to %s", self.output_folder_path)

    def _close_recording(self) -> None:
        """No completing sample is taken any more; the captures waiting are settled by the samples that still come,
        for at most `STOP_WAIT`, which only a track that stopped with the recording runs out. Each camera's files are
        then finished into the recording's folder, each on its own thread, and the stop waits for them."""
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

        self._close_rows()
        for c in range(self.num_cams):
            self._finish(c)
        for finish in self.finishes:
            finish.join()
        self.finishes.clear()
        if self._unfinished is not None:
            self._unfinished.join()
        self._remove_temp_folder()
        self._update_counts()
        logger.info("Recorder stopped")

    def _finish(self, cam_id: int) -> None:
        if self.folder_path is None:
            return
        finish = Thread(target=self._finish_parts, args=(cam_id,), name='RecorderFinish')     # the cameras' finishes at once
        finish.start()
        self.finishes.append(finish)

    def _finish_parts(self, cam_id: int) -> None:
        """A camera's thread: its parts into the recording's folder; a failure is logged, and its parts stay."""
        try:
            if not finish_chunk(self._files(cam_id), self.output_folder_path):
                logger.error("Camera %d's recording not finished: its parts stay in %s", cam_id, self.folder_path)
        except Exception:
            logger.exception("Camera %d's recording not finished", cam_id)

    def _remove_temp_folder(self) -> None:
        if self.folder_path is not None and self.folder_path.exists():
            try:
                self.folder_path.rmdir()
            except OSError:
                logger.warning("Temp folder not empty, leaving: %s", self.folder_path)

    def _update_recording(self) -> None:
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
        than one capture per pass can keep up with."""
        for c in range(self.num_cams):
            while True:
                try:
                    capture: RecordedCapture = self.frames[c].get_nowait()
                except Empty:
                    break
                self._write_capture(c, capture)

    def _write_capture(self, cam_id: int, capture: RecordedCapture) -> None:
        """A capture into the camera's files: each sample encoded by its producer, then every picture track,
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
        for name, picture in pictures.items():
            self._last[cam_id][name] = picture
            self.writers[cam_id][name].submit_frame(picture.image, picture.nv12)
        rows: ChunkWriter | None = self.rows.get(cam_id)
        if rows is None:
            return
        lines: dict[str, list[Row]] = {header.name: encoded[header.name] for header in self.lines if header.name in encoded}
        came: dict[str, float | None] = {header.name: latencies[header.name] for header in self.headers
                                         if isinstance(encoded.get(header.name), Picture) or header.name in lines}
        rows.write(capture.timestamp, lines, came, self._infos[cam_id])

    def _encode(self, capture: RecordedCapture) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, float | None]]:
        """Each of the capture's samples through its producer: the pictures and rows by track, the fixed info of its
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
            self.recording_join.submit(sample)

    def add_start_callback(self, callback: Callable[[Path], None]) -> None:
        """Called with a recording's folder once it has started, before its first frame is taken."""
        self._start_callbacks.add_callback(callback)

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
        if self._get_state() == RecState.IDLE:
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
    def _on_start(self, _=None) -> None:
        self.start_recording(self.settings.name)

    def _on_stop(self, _=None) -> None:
        self.end_recording()
