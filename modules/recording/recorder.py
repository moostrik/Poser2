"""Records every camera's frames to chunked clips: one ffmpeg stream per camera and image track (`Track`:
the color, the depth, its confidence), files named `<cam>_<track>_<chunk>` in a folder named after the start time,
written to a temp folder
and, when a chunk ends, merged into one `<cam>_<chunk>.mkv` per camera with the metadata attached
(`chunk.merge_chunk`), or with `Container.MP4` kept as `<cam>_C_<chunk>.mp4` beside `<cam>_M_<chunk>.jsonl`:
the chunk's info line and one line per frame.

The items of one capture are brought together by a `RecordingJoin`, on its own thread, which this
recorder's thread starts and stops: the color frame, its depth when the recorder records depth
(`depth`) and the camera sends it, the camera's tracklets and the host's poses,
each part settled by the order its track comes in. A camera that sends no depth is recorded color
only. What waits for the encoders, queued here and in the writers, is bounded in bytes (`HELD`); beyond
it a capture is dropped whole, before any part of it is written, so every track and the metadata of a
chunk hold the same frames. A recorder given `ChunkSettings` cuts its recording into chunks; without them it writes
one chunk from start to stop. A split cuts every camera's chunk at one capture time, all in one pass: a camera
holds its first capture after it until every camera holds one, or for at most `SPLIT_WAIT`, and goes on in the new
chunk with it; a stop drops a split still waiting, so every camera ends at the same chunk. The recorder's thread fires
its own `split` every `split_seconds` of a recording, counted from its start, so the chunks do not drift; a `split`
shared to another recorder splits that one with it. Another recorder of
the session hears the folder of a recording that started, each cut's capture time once it is made, and the stop
(`add_start_callback`, `add_cut_callback`, `add_stop_callback`), on this recorder's thread. On stop no frame is taken any more, and the captures
still waiting are settled by the parts that still come, for at most `STOP_WAIT`. Recordings hold the frames as the camera delivered them,
`straightened` by the camera itself or not (`ChunkInfo.straightened`, its first frame's), and the tracklets and
poses in the straight image the models see; `mirror` says the frames are still to be mirrored, and replay applies it
with the app's rotation. What a
capture went without was lost upstream and is not counted here. Every image track shares `keyframe_interval`. The depth's
confidence rides on its depth frame and goes into a track of its own, which every chunk with depth has
(`ChunkInfo.confidence`); a depth that came without one is a fault, and its capture is dropped whole."""

import logging
from threading import Thread, Lock, Event
from pathlib import Path
import time
from enum import Enum, auto
from queue import Queue, Empty
from typing import Callable, TextIO

from modules.camera import CameraFrame, CameraTracklets, FrameType
from modules.pose import FrameDict
from modules.settings import BaseSettings, Field, Widget
from modules.utils import Broadcast, DropWarning, Waker
from modules.video import ClipCodec, DEPTH_CODEC, DEPTH_HARDWARE, DEPTH_STEP_MM, Hardware, StreamWriter

from .chunk import DEPTH_SUFFIX, IMAGE_TRACKS, ChunkInfo, Track, Container, FrameMetadata, finish_unmerged, frame_line, \
    info_line, keep_chunk, make_chunk_name, make_file_name, make_folder_name, make_metadata_name, merge_chunk
from .recording_join import KEPT, FramePoses, RecordedCapture, RecordingJoin

logger = logging.getLogger(__name__)


class RecorderSettings(BaseSettings):
    enabled:            Field[bool]             = Field(True, block=True, description="Enable video recording")
    recording:          Field[bool]             = Field(False, access=Field.DISPLAY, description="Whether a recording runs")
    name:               Field[str]              = Field("", widget=Widget.input, description="Recording name")
    start:              Field[bool]             = Field(False, widget=Widget.button, description="Start recording")
    stop:               Field[bool]             = Field(False, widget=Widget.button, description="Stop recording")
    join_queued:        Field[int]              = Field(0, access=Field.DISPLAY, description="Items waiting in the join's inbox")

    video_codec:        Field[ClipCodec]        = Field(ClipCodec.H264, access=Field.INIT, block=True, description="The color's codec")
    video_quality:      Field[int]              = Field(0, min=0, max=51, access=Field.INIT, description="Video constant quality, lower is better (0 = encoder default)")
    keyframe_interval:  Field[int]              = Field(0, access=Field.INIT, description="Keyframe interval in frames (0 = encoder default, 1 = every frame)")
    container:          Field[Container]        = Field(Container.MKV, access=Field.INIT, description="Chunk file: mkv with depth and metadata, or mp4 with the metadata beside")
    video_encoder:      Field[Hardware]         = Field(Hardware.iGPU, access=Field.INIT, description="The chip the color is encoded on")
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
QUEUED_PER_FRAME: int = 3       # the items of one frame in the join's inbox: the frame, its tracklets, the poses


def _latency(arrival: float | None, timestamp: float) -> float | None:
    return arrival - timestamp if arrival is not None else None


class RecState(Enum):
    IDLE =  auto()
    START = auto()
    REC =   auto()
    STOP =  auto()

class Recorder(Thread):
    def __init__(self, settings: RecorderSettings, num_cams: int, data_path: str = "", depth: bool = False,
                 chunks: ChunkSettings | None = None) -> None:
        """``depth``: each camera's depth and its confidence are recorded beside its color, where it sends them.
        ``chunks``: the recording is cut into chunks by them; None, one chunk from start to stop."""
        super().__init__()
        self.chunk_settings: ChunkSettings | None = chunks
        self.temp_path: Path = Path(settings.temp_path)
        self.data_path: str = data_path

        self.settings: RecorderSettings = settings
        self.num_cams: int = num_cams

        self.container: Container = settings.container
        self.with_depth: bool = depth
        if self.container == Container.MP4 and self.with_depth:
            logger.warning("An mp4 chunk holds no depth: recording color only")
            self.with_depth = False
        self.types: list[FrameType] = [FrameType.VIDEO] + ([FrameType.DEPTH] if self.with_depth else [])     # the frames taken
        self.tracks: list[Track] = [Track.VIDEO] + ([Track.DEPTH, Track.CONFIDENCE] if self.with_depth else [])  # the image tracks written
        self.recorders: dict[int, dict[Track, StreamWriter]] = {}
        self.frames: dict[int, Queue[RecordedCapture]] = {}
        self._held_lock: Lock = Lock()
        self._queued_bytes: int = 0                     # what the queues here hold
        self._drop_warning: DropWarning = DropWarning('Recorder captures')
        self._queue_warned: bool = False                # the join's inbox was warned of, this recording
        self._join_queued: int = 0                      # the join's inbox as last shown on the panel
        self._fault_logged: bool = False                # a depth without a confidence was logged, this recording
        self._unmerged: Thread | None = None            # what a crash left, merged beside the recording
        self.recording_join: RecordingJoin = RecordingJoin(self.with_depth)
        self.recording_join.add_capture_callback(self._on_capture)
        self.metadata: dict[int, TextIO] = {}
        self.metadata_frames: dict[int, int] = {}       # the frames of each camera's chunk so far
        self.chunks: dict[int, int] = {}                # each camera's chunk
        self.expected: dict[int, tuple[bool, bool, bool]] = {}  # each camera's tracklet, pose and player tracks (`expect_tracks`)
        self.folder_path: Path | None = None

        for c in range(num_cams):
            self.recorders[c] = {}
            self.frames[c] = Queue()
            self.recorders[c][Track.VIDEO] = StreamWriter(settings.video_codec, settings.video_encoder, settings.keyframe_interval,
                                                                settings.video_quality)
            if self.with_depth:
                self.recorders[c][Track.DEPTH] = StreamWriter(DEPTH_CODEC, DEPTH_HARDWARE, settings.keyframe_interval)
                self.recorders[c][Track.CONFIDENCE] = StreamWriter(DEPTH_CODEC, DEPTH_HARDWARE, settings.keyframe_interval,
                                                                         b_frames=False)     # gray, seeks with the depth

        if self.with_depth and settings.keyframe_interval <= 0:
            logger.warning("keyframe_interval 0 with depth: each encoder picks its own keyframes, so seeking will show the wrong depth")

        # The color track's file: the chunk itself in an mp4, an mkv merged into the chunk's otherwise; a raw stream
        # has no timestamps, and the merge refuses it.
        self.suffix: str = Container.MP4.value if self.container == Container.MP4 else Container.MKV.value
        self.split_requested = Event()
        self._split_at: float | None = None             # the capture time the chunks are cut after, while a split goes on
        self._held: dict[int, RecordedCapture] = {}     # each camera's first capture after it, until the cut
        self._split_request_time: float = float('-inf')
        self._newest: dict[int, float] = {}             # each camera's newest color frame handed in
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
                    self._stop_recording()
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
            self._stop_recording()
        self.recording_join.stop()
        self._set_state(RecState.IDLE)

    def _begin(self) -> None:
        """Start a recording; one that fails to start is given up once, and says why."""
        try:
            self._start_recording()
        except Exception:
            logger.exception("Recording could not start")
            for writers in self.recorders.values():
                for writer in writers.values():
                    writer.stop()
            self._close_metadata()
            self._set_state(RecState.IDLE)
            self.settings.recording = False
            return
        self._start_callbacks(self.output_folder_path)
        self._chunk_start = time.perf_counter()
        self._set_state(RecState.REC)

    def _track_path(self, cam_id: int, track: Track, chunk_index: int) -> Path:
        assert self.folder_path is not None
        suffix: str = self.suffix if track == Track.VIDEO else DEPTH_SUFFIX
        return self.folder_path / make_file_name(cam_id, track, chunk_index, suffix)

    def _metadata_path(self, cam_id: int, chunk_index: int) -> Path:
        assert self.folder_path is not None
        return self.folder_path / make_metadata_name(cam_id, chunk_index)

    def _open_metadata(self, cam_id: int) -> None:
        self.metadata[cam_id] = self._metadata_path(cam_id, self.chunks[cam_id]).open('w', encoding='utf-8')
        self.metadata_frames[cam_id] = 0

    def _close_metadata(self, cam_id: int | None = None) -> None:
        for c in [cam_id] if cam_id is not None else list(self.metadata):
            file: TextIO | None = self.metadata.pop(c, None)
            if file is not None:
                file.close()

    def _start_recording(self) -> None:
        output_path: Path = Path(self.data_path) / self.settings.output_path
        if self._unmerged is None or not self._unmerged.is_alive():        # what a crash left, beside the recording
            left: list[Path] = [entry for entry in self.temp_path.iterdir() if entry.is_dir()] if self.temp_path.is_dir() else []
            self._unmerged = Thread(target=finish_unmerged, args=(left, output_path, self.container), daemon=True,
                                    name='RecorderUnmerged')
            self._unmerged.start()

        self.folder_name = make_folder_name(self.settings.name, output_path)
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
        self._split_at = None
        self._held.clear()
        self.split_requested.clear()
        for c in range(self.num_cams):
            self.chunks[c] = 0
            for t in self.tracks:
                self.recorders[c][t].start(str(self._track_path(c, t, 0)), self.settings.fps)
            self._open_metadata(c)

        logger.info("Recorder started to %s", self.output_folder_path)

    def _stop_recording(self) -> None:
        """No frame is taken any more; the captures waiting are settled by the tracklets and poses that still come,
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
        for c in range(self.num_cams):
            for t in self.tracks:
                self.recorders[c][t].stop()

        self._close_metadata()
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
        """Cut a camera's chunk, on the recorder's thread, between its captures: its tracks and its metadata go on
        in the next chunk together."""
        old_chunk: int = self.chunks[cam_id]
        self.chunks[cam_id] = old_chunk + 1
        for t in self.tracks:
            self.recorders[cam_id][t].split(str(self._track_path(cam_id, t, old_chunk + 1)), self.settings.fps)
        self._close_metadata(cam_id)
        self._open_metadata(cam_id)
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
        video, depth, confidence = (self._track_path(cam_id, track, chunk_index) for track in IMAGE_TRACKS)
        metadata: Path = self._metadata_path(cam_id, chunk_index)
        if not (video.exists() and metadata.exists()):
            for part in (video, depth, confidence, metadata):
                part.unlink(missing_ok=True)    # a chunk that never got a frame
            return
        if self.container == Container.MP4:
            keep_chunk(video, metadata, self.output_folder_path)
            return
        # A camera that sent no depth has neither: their writers never got a frame, and opened no file
        merge_chunk(video, depth if depth.exists() else None, confidence if confidence.exists() else None, metadata,
                    self.output_folder_path / make_chunk_name(cam_id, chunk_index))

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
        failed: list[str] = [w.output_file for writers in self.recorders.values() for w in writers.values() if w.failed]
        if failed:
            logger.error("Recording ended: the encoder of %s died", ', '.join(failed))
            self._on_stop()

    def _update_counts(self) -> None:
        """The drops warned of, and the join's inbox to the panel when it changes; a warning, once a recording, when the inbox
        holds more than a `KEPT` window of every camera's items."""
        self._drop_warning.warn(time.perf_counter())
        queued: int = self.recording_join.queued
        if self._join_queued != queued:
            self._join_queued = queued
            self.settings.join_queued = queued
        limit: int = QUEUED_PER_FRAME * KEPT * self.num_cams
        if queued > limit and not self._queue_warned:
            self._queue_warned = True
            logger.warning("Recorder: %d items wait in the join's inbox, past %d: the join falls behind", queued, limit)

    def _write_queued(self) -> None:
        """Everything queued, on every pass: with depth three image tracks arrive per camera at the full frame rate, more
        than one frame per pass can keep up with. While a split waits, a camera's first capture after its time is held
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
                if self._split_at is not None and capture.video.timestamp > self._split_at:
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
        """A capture into the camera's current chunk: its tracks and its metadata; its bytes leave the bound."""
        with self._held_lock:
            self._queued_bytes -= capture.nbytes
        self.recorders[cam_id][Track.VIDEO].submit_frame(capture.video.image, capture.video.nv12)
        depth: CameraFrame | None = capture.depth
        if depth is not None:
            assert depth.confidence is not None         # a depth without one was dropped with its capture (`_on_capture`)
            self.recorders[cam_id][Track.DEPTH].submit_frame(depth.image)
            self.recorders[cam_id][Track.CONFIDENCE].submit_frame(depth.confidence)
        self._write_metadata(cam_id, capture)

    def _write_metadata(self, cam_id: int, capture: RecordedCapture) -> None:
        file: TextIO | None = self.metadata.get(cam_id)
        if file is None:
            return
        frame: CameraFrame = capture.video
        count: int = self.metadata_frames[cam_id]
        if count == 0:
            height: int = frame.image.shape[0] * 2 // 3 if frame.nv12 else frame.image.shape[0]
            alignment = capture.depth.alignment if capture.depth is not None else None
            with_tracklets, with_poses, with_players = self.expected.get(cam_id, (False, False, False))
            file.write(info_line(ChunkInfo(frame.image.shape[1], height, frame.intrinsics, frame.mirror, self.settings.fps,
                                           alignment, capture.depth is not None, capture.depth is not None,
                                           with_tracklets, with_poses, frame.straightened, DEPTH_STEP_MM, with_players)))
        tracklets: CameraTracklets | None = capture.tracklets
        poses: FramePoses | None = capture.poses
        file.write(frame_line(count, FrameMetadata(
            frame.timestamp, frame.readings, _latency(frame.arrival, frame.timestamp),
            tracklets.tracklets if tracklets is not None else None,
            _latency(tracklets.arrival, tracklets.timestamp) if tracklets is not None else None,
            poses.poses if poses is not None else None,
            _latency(poses.arrival, frame.timestamp) if poses is not None else None,
            frame.source_frame,
            tracklets.players if tracklets is not None else None)))
        self.metadata_frames[cam_id] = count + 1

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
    def submit_frame(self, frame: CameraFrame) -> None:
        """A camera's frame callback: while recording, a frame of a kind the recorder writes to its join,
        which puts each capture on the queue once it is complete."""
        if frame.kind in self.types and self._get_state() == RecState.REC:
            if frame.kind == FrameType.VIDEO:
                with self._held_lock:
                    self._newest[frame.cam_id] = max(frame.timestamp, self._newest.get(frame.cam_id, float('-inf')))
            self.recording_join.submit_frame(frame)

    def submit_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The tracklets in the straight image, the camera's or the PC detector's: while recording, to the join; an error
        for those not in it, as a recording's are by its layout."""
        if not cam_tracklets.straightened:
            raise ValueError(f'camera {cam_tracklets.cam_id}: the recorder takes straightened tracklets only')
        if self._taking_parts():
            self.recording_join.submit_tracklets(cam_tracklets)

    def expect_tracks(self, cam_id: int, tracklets: bool, poses: bool, players: bool = False) -> None:
        """Whether the camera sends tracklets, with them the players it holds (`CameraTracklets.players`), and the app hands on its images' poses (`submit_poses`): said before a recording starts, so its first frame waits for them as every later one does. A chunk of the
        camera then holds those tracks, its info line says so, however many came."""
        self.expected[cam_id] = (tracklets, poses, players)
        self.recording_join.expect_tracks(cam_id, tracklets, poses)

    def submit_poses(self, poses: FrameDict, timestamps: dict[int, float], arrival: float) -> None:
        """An image set's poses with its capture times by camera, handed over at `arrival`: while recording, to the
        join, which packs them."""
        if self._taking_parts():
            self.recording_join.submit_poses(poses, timestamps, arrival)

    def _taking_parts(self) -> bool:
        """The tracklets and poses are taken while recording and while it stops: the captures waiting for them
        when the recording stops are settled by those of the frames after it."""
        return self._get_state() in (RecState.REC, RecState.STOP)

    def add_start_callback(self, callback: Callable[[Path], None]) -> None:
        """Called with a recording's folder once it has started, before its first frame is taken."""
        self._start_callbacks.add_callback(callback)

    def add_cut_callback(self, callback: Callable[[float], None]) -> None:
        """Called with a cut's capture time once every camera's chunk is cut after it."""
        self._cut_callbacks.add_callback(callback)

    def add_stop_callback(self, callback: Callable[[], None]) -> None:
        """Called when a recording has taken its last capture."""
        self._stop_callbacks.add_callback(callback)

    def _on_capture(self, capture: RecordedCapture) -> None:
        """A capture the join sent out, to the queue for the recorder's thread; dropped whole, and counted, when
        its depth has no confidence, and while what waits for the encoders, here and in the writers, holds more than
        `HELD`."""
        if capture.depth is not None and capture.depth.confidence is None:
            self._drop_warning.add()
            if not self._fault_logged:
                self._fault_logged = True
                logger.error("Recorder: camera %d's depth came without a confidence; its captures are dropped", capture.video.cam_id)
            return
        writers: int = sum(w.queued_bytes for ws in self.recorders.values() for w in ws.values())
        with self._held_lock:
            if self._queued_bytes + writers + capture.nbytes > HELD:
                self._drop_warning.add()
                return
            self._queued_bytes += capture.nbytes
        self.frames[capture.video.cam_id].put(capture)
        self._waker.set()

    # SETTINGS CALLBACKS
    def _on_enabled(self, value: bool) -> None:
        if not value:
            self._on_stop()

    def _on_start(self, _=None) -> None:
        if self.settings.enabled and self._get_state() == RecState.IDLE:
            self._set_state(RecState.START)
            self.settings.recording = True
            self._waker.set()

    def _on_stop(self, _=None) -> None:
        if self._get_state() in (RecState.START, RecState.REC):
            self._set_state(RecState.STOP)
            self.settings.recording = False
            self._waker.set()

    def _on_split(self, _=None) -> None:
        """A split cuts after the newest frame any camera handed in by now: what came before it ends its chunk."""
        if self._get_state() == RecState.REC:
            with self._held_lock:
                self._split_request_time = max(self._newest.values(), default=float('-inf'))
            self.split_requested.set()
            self._waker.set()
