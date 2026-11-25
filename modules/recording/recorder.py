"""Records every camera's frames to chunked clips: one ffmpeg stream per camera and chunk stream (`ChunkStream`:
the color, the depth, its confidence), files named `<cam>_<stream>_<chunk>` in a folder named after the start time,
written to a temp folder
and, when a chunk ends, merged into one `<cam>_<chunk>.mkv` per camera with the metadata attached
(`chunk.merge_chunk`), or with `Container.MP4` kept as `<cam>_C_<chunk>.mp4` beside `<cam>_M_<chunk>.jsonl`:
the chunk's info line and one line per frame.

The items of one capture are brought together by a `RecordingJoin`, on its own thread, which this
recorder's thread starts and stops: the color frame, its depth when
DEPTH is in `video_frame_types` and the camera sends it, the camera's tracklets and the host's poses,
each part settled by the order its stream comes in. A camera that sends no depth is recorded color
only. What waits for the encoders, queued here and in the writers, is bounded in bytes (`HELD`); beyond
it a capture is dropped whole, before any part of it is written, so every stream and the metadata of a
chunk hold the same frames. A split cuts every camera's chunk at one capture time, all in one pass: a camera
holds its first capture after it until every camera holds one, or for at most `SPLIT_WAIT`, and goes on in the new
chunk with it; a stop drops a split still waiting, so every camera ends at the same chunk. On stop no frame is taken any more, and the captures
still waiting are settled by the parts that still come, for at most `STOP_WAIT`. Recordings hold what
the camera delivered, not straightened, turned or mirrored;
`rotate90`, `flip_v` and `flip_h` say the frames are still to be turned and flipped, and replay applies them. What a
capture went without is counted on the panel and warned of. Every stream shares `keyframe_interval`. The depth's
confidence rides on its depth frame and goes into a stream of its own when the chunk's first depth has one
(`ChunkInfo.confidence`); a later depth without one gets 255, sure."""

import logging
from threading import Thread, Lock, Event
from pathlib import Path
import time
from enum import Enum, auto
from queue import Queue, Empty
from typing import TextIO

import numpy as np

from modules.camera import CameraFrame, CameraTracklets, FrameType
from modules.pose import FrameDict
from modules.settings import BaseSettings, Field, Widget
from modules.utils import Waker
from modules.video import ClipCodec, DEPTH_CODEC, DEPTH_HARDWARE, Hardware, StreamWriter

from .chunk import DEPTH_SUFFIX, ChunkInfo, ChunkStream, Container, FrameMetadata, chunk_streams, finish_unmerged, frame_line, \
    info_line, keep_chunk, make_chunk_name, make_file_name, make_folder_name, make_metadata_name, merge_chunk
from .recording_join import KEPT, FramePoses, RecordedCapture, RecordingJoin

logger = logging.getLogger(__name__)


class RecorderSettings(BaseSettings):

    # ── Initial settings ───────────────────────────────────────────────
    num_cams:           Field[int]              = Field(1, access=Field.INIT, description="Number of cameras")
    fps:                Field[float]            = Field(30.0, access=Field.INIT, description="Camera frame rate (fps)")
    keyframe_interval:  Field[int]              = Field(0, access=Field.INIT, description="Keyframe interval in frames (0 = encoder default, 1 = every frame)")
    temp_path:          Field[str]              = Field("temp", access=Field.INIT, description="Temporary files directory")
    video_encoder:      Field[Hardware]         = Field(Hardware.iGPU, access=Field.INIT, description="The chip the color is encoded on")
    video_codec:        Field[ClipCodec]        = Field(ClipCodec.H264, access=Field.INIT, description="The color's codec")
    container:          Field[Container]        = Field(Container.MKV, access=Field.INIT, description="Chunk file: mkv with depth and metadata, or mp4 with the metadata beside")
    video_quality:      Field[int]              = Field(0, min=0, max=51, access=Field.INIT, description="Video constant quality, lower is better (0 = encoder default)")
    video_frame_types:  Field[list[FrameType]]  = Field([FrameType.VIDEO], access=Field.INIT, description="Frame types to record", visible=False)

    # ── Recording controls ────────────────────────────────────────────
    enabled:            Field[bool]             = Field(True, widget=Widget.switch, description="Enable video recording")
    start:              Field[bool]             = Field(False, widget=Widget.button, description="Start recording")
    stop:               Field[bool]             = Field(False, widget=Widget.button, description="Stop recording")
    recording:          Field[bool]             = Field(False, access=Field.READ, description="Whether a recording runs")
    split:              Field[bool]             = Field(False, widget=Widget.button, description="Split chunk")
    output_path:        Field[str]              = Field("recordings", access=Field.INIT, description="Video recordings directory")
    name:               Field[str]              = Field("", widget=Widget.input, description="Recording name")

    # ── What a recording went without ─────────────────────────────────
    missed_depth:       Field[int]              = Field(0, access=Field.READ, description="Color frames left out, their depth missing")
    missed_color:       Field[int]              = Field(0, access=Field.READ, description="Depth frames left out, their color frame missing")
    missed_tracklets:   Field[int]              = Field(0, access=Field.READ, description="Frames recorded without their tracklets")
    missed_poses:       Field[int]              = Field(0, access=Field.READ, description="Frames recorded without the poses asked for")
    dropped:            Field[int]              = Field(0, access=Field.READ, description="Frames dropped because the writing fell behind")
    join_queued:        Field[int]              = Field(0, access=Field.READ, description="Items waiting in the join's inbox")


STOP_WAIT: float = 1.0          # s a stopping recording waits for the parts its last captures wait for
PASS: float = 0.01              # s the recorder's thread waits at most between passes, without a wake
SPLIT_WAIT: float = 1.0         # s the cameras wait for each other at a split, before every camera is cut anyway
HELD: int = 1 << 30             # bytes waiting for the encoders, queued here and in the writers: 1 GB
SURE: int = 255                 # the confidence of a depth that came without one, in a chunk that records it
QUEUED_PER_FRAME: int = 4       # the items of one frame in the join's inbox: the frame, its tracklets, whether poses were asked, the poses


def _latency(arrival: float | None, timestamp: float) -> float | None:
    return arrival - timestamp if arrival is not None else None


class RecState(Enum):
    IDLE =  auto()
    START = auto()
    REC =   auto()
    STOP =  auto()

class Recorder(Thread):
    def __init__(self, settings: RecorderSettings, data_path: str = "") -> None:
        super().__init__()
        self.temp_path: Path = Path(settings.temp_path)
        self.data_path: str = data_path

        self.settings: RecorderSettings = settings

        self.container: Container = settings.container
        self.types: list[FrameType] = list(settings.video_frame_types)      # the streams written
        if self.container == Container.MP4 and FrameType.DEPTH in self.types:
            logger.warning("An mp4 chunk holds no depth: recording color only")
            self.types.remove(FrameType.DEPTH)
        self.with_depth: bool = FrameType.DEPTH in self.types
        self.streams: list[ChunkStream] = chunk_streams(self.types)
        self.recorders: dict[int, dict[ChunkStream, StreamWriter]] = {}
        self.frames: dict[int, Queue[RecordedCapture]] = {}
        self._held_lock: Lock = Lock()
        self._queued_bytes: int = 0                     # what the queues here hold
        self._dropped: int = 0                          # captures dropped whole for the bound, this recording
        self._queue_warned: bool = False                # the join's inbox was warned of, this recording
        self._unmerged: Thread | None = None            # what a crash left, merged beside the recording
        self.recording_join: RecordingJoin = RecordingJoin(self.with_depth)
        self.recording_join.add_capture_callback(self._on_capture)
        self.metadata: dict[int, TextIO] = {}
        self.metadata_frames: dict[int, int] = {}       # the frames of each camera's chunk so far
        self.chunks: dict[int, int] = {}                # each camera's chunk
        self.with_confidence: dict[int, bool] = {}      # each camera's chunk records the depth's confidence
        self.folder_path: Path | None = None

        for c in range(settings.num_cams):
            self.recorders[c] = {}
            self.frames[c] = Queue()
            self.recorders[c][ChunkStream.VIDEO] = StreamWriter(settings.video_codec, settings.video_encoder, settings.keyframe_interval,
                                                                settings.video_quality)
            if self.with_depth:
                self.recorders[c][ChunkStream.DEPTH] = StreamWriter(DEPTH_CODEC, DEPTH_HARDWARE, settings.keyframe_interval)
                self.recorders[c][ChunkStream.CONFIDENCE] = StreamWriter(DEPTH_CODEC, DEPTH_HARDWARE, settings.keyframe_interval,
                                                                         b_frames=False)     # gray, seeks with the depth

        if self.with_depth and settings.keyframe_interval <= 0:
            logger.warning("keyframe_interval 0 with depth: each encoder picks its own keyframes, so seeking will show the wrong depth")

        # The color stream's file: the chunk itself in an mp4, an mkv merged into the chunk's otherwise; a raw stream
        # has no timestamps, and the merge refuses it.
        self.suffix: str = Container.MP4.value if self.container == Container.MP4 else Container.MKV.value
        self.split_requested = Event()
        self._split_at: float | None = None             # the capture time the chunks are cut after, while a split goes on
        self._held: dict[int, RecordedCapture] = {}     # each camera's first capture after it, until the cut
        self._split_request_time: float = float('-inf')
        self._newest: dict[int, float] = {}             # each camera's newest color frame handed in
        self._split_deadline: float = 0.0
        self.merges: list[Thread] = []

        self.state: RecState = RecState.IDLE
        self.state_lock = Lock()
        self.stop_event = Event()
        self._waker: Waker = Waker()        # set by a settings callback, a capture and stop

        self.settings.bind(RecorderSettings.start, self._on_start)
        self.settings.bind(RecorderSettings.stop, self._on_stop)
        self.settings.bind(RecorderSettings.split, self._on_split)
        self.settings.bind(RecorderSettings.enabled, self._on_enabled)

    def stop(self) -> None:
        self.stop_event.set()
        self._waker.set()
        self.join()
        self.settings.unbind(RecorderSettings.start, self._on_start)
        self.settings.unbind(RecorderSettings.stop, self._on_stop)
        self.settings.unbind(RecorderSettings.split, self._on_split)
        self.settings.unbind(RecorderSettings.enabled, self._on_enabled)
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

            self._waker.wait(time.perf_counter() + PASS)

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
        self._set_state(RecState.REC)

    def _stream_path(self, cam_id: int, stream: ChunkStream, chunk_index: int) -> Path:
        assert self.folder_path is not None
        suffix: str = self.suffix if stream == ChunkStream.VIDEO else DEPTH_SUFFIX
        return self.folder_path / make_file_name(cam_id, stream, chunk_index, suffix)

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
            self._unmerged = Thread(target=finish_unmerged, args=(self.temp_path, output_path, self.container), daemon=True,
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
            self._dropped = 0
            self._newest.clear()
        self._queue_warned = False
        self._split_at = None
        self._held.clear()
        self.split_requested.clear()
        for c in range(self.settings.num_cams):
            self.chunks[c] = 0
            for t in self.streams:
                self.recorders[c][t].start(str(self._stream_path(c, t, 0)), self.settings.fps)
            self._open_metadata(c)

        logger.info("Recorder started to %s", self.output_folder_path)

    def _stop_recording(self) -> None:
        """No frame is taken any more; the captures waiting are settled by the tracklets and poses that still come,
        for at most `STOP_WAIT`, which only a stream that stopped with the recording runs out. A split still waiting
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
        for c in range(self.settings.num_cams):
            for t in self.streams:
                self.recorders[c][t].stop()

        self._close_metadata()
        for c in range(self.settings.num_cams):
            self._finish_chunk(c, self.chunks.get(c, 0))
        for merge in self.merges:
            merge.join()
        self.merges.clear()
        if self._unmerged is not None:
            self._unmerged.join()
        self._remove_temp_folder()
        self._update_missed()
        self.recording_join.missed.warn()
        logger.info("Recorder stopped")

    def _split_camera(self, cam_id: int) -> None:
        """Cut a camera's chunk, on the recorder's thread, between its captures: its streams and its metadata go on
        in the next chunk together."""
        old_chunk: int = self.chunks[cam_id]
        self.chunks[cam_id] = old_chunk + 1
        for t in self.streams:
            self.recorders[cam_id][t].split(str(self._stream_path(cam_id, t, old_chunk + 1)), self.settings.fps)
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
        video, depth, confidence = (self._stream_path(cam_id, stream, chunk_index) for stream in ChunkStream)
        metadata: Path = self._metadata_path(cam_id, chunk_index)
        if not (video.exists() and metadata.exists()):
            for part in (video, depth, confidence, metadata):
                part.unlink(missing_ok=True)    # a chunk that never got a frame
            return
        if self.container == Container.MP4:
            keep_chunk(video, metadata, self.output_folder_path)
            return
        # A camera that sent no depth or no confidence has none: its writer never got a frame, and opened no file
        merge_chunk(video, depth if depth.exists() else None, confidence if confidence.exists() else None, metadata,
                    self.output_folder_path / make_chunk_name(cam_id, chunk_index))

    def _remove_temp_folder(self) -> None:
        if self.folder_path is not None and self.folder_path.exists():
            try:
                self.folder_path.rmdir()
            except OSError:
                logger.warning("Temp folder not empty, leaving: %s", self.folder_path)

    def _update_recording(self) -> None:
        if self.split_requested.is_set() and self._split_at is None:     # cut after the newest frame come when asked
            self.split_requested.clear()
            self._split_at = self._split_request_time
            self._split_deadline = time.perf_counter() + SPLIT_WAIT
        self._write_queued()
        if self._split_at is not None and time.perf_counter() > self._split_deadline:
            self._cut()                 # a camera with no capture after the split time is cut too
            self._write_queued()
        self._update_missed()
        self.recording_join.missed.warn()
        failed: list[str] = [w.output_file for writers in self.recorders.values() for w in writers.values() if w.failed]
        if failed:
            logger.error("Recording ended: the encoder of %s died", ', '.join(failed))
            self._on_stop()

    def _update_missed(self) -> None:
        """The counts of what a recording went without and the join's inbox, to the panel when they change; a warning,
        once a recording, when the inbox holds more than a `KEPT` window of every camera's items."""
        depth, color, tracklets, poses = (self.recording_join.missed.total(part) for part in ('depth', 'color', 'tracklets', 'poses'))
        if self.settings.missed_depth != depth:
            self.settings.missed_depth = depth
        if self.settings.missed_color != color:
            self.settings.missed_color = color
        if self.settings.missed_tracklets != tracklets:
            self.settings.missed_tracklets = tracklets
        if self.settings.missed_poses != poses:
            self.settings.missed_poses = poses
        with self._held_lock:
            dropped: int = self._dropped
        if self.settings.dropped != dropped:
            self.settings.dropped = dropped
        queued: int = self.recording_join.queued
        if self.settings.join_queued != queued:
            self.settings.join_queued = queued
        limit: int = QUEUED_PER_FRAME * KEPT * self.settings.num_cams
        if queued > limit and not self._queue_warned:
            self._queue_warned = True
            logger.warning("Recorder: %d items wait in the join's inbox, past %d: the join falls behind", queued, limit)

    def _write_queued(self) -> None:
        """Everything queued, on every pass: with depth three streams arrive per camera at the full frame rate, more
        than one frame per pass can keep up with. While a split waits, a camera's first capture after its time is held
        and its queue read no further; once every camera holds one, they are cut together."""
        self._take_queued()
        if self._split_at is not None and len(self._held) == self.settings.num_cams:
            self._cut()
            self._take_queued()

    def _take_queued(self) -> None:
        """Every camera's queue written, up to a capture after a waiting split's time, which is held."""
        for c in range(self.settings.num_cams):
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
        for c in range(self.settings.num_cams):
            self._split_camera(c)
        self._split_at = None
        for c, capture in sorted(self._held.items()):
            self._write_capture(c, capture)
        self._held.clear()

    def _write_capture(self, cam_id: int, capture: RecordedCapture) -> None:
        """A capture into the camera's current chunk: its streams and its metadata; its bytes leave the bound."""
        with self._held_lock:
            self._queued_bytes -= capture.nbytes
        self.recorders[cam_id][ChunkStream.VIDEO].submit_frame(capture.video.image, capture.video.nv12)
        depth: CameraFrame | None = capture.depth
        if self.metadata_frames.get(cam_id, 0) == 0:     # the chunk's first capture says whether it records a confidence
            self.with_confidence[cam_id] = depth is not None and depth.confidence is not None
        if depth is not None:
            self.recorders[cam_id][ChunkStream.DEPTH].submit_frame(depth.image)
            if self.with_confidence[cam_id]:
                confidence = depth.confidence if depth.confidence is not None else np.full(depth.image.shape, SURE, np.uint8)
                self.recorders[cam_id][ChunkStream.CONFIDENCE].submit_frame(confidence)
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
            file.write(info_line(ChunkInfo(frame.image.shape[1], height, frame.intrinsics, frame.flip_h, self.settings.fps,
                                           alignment, capture.depth is not None, self.with_confidence.get(cam_id, False),
                                           frame.rotate90, frame.flip_v)))
        tracklets: CameraTracklets | None = capture.tracklets
        poses: FramePoses | None = capture.poses
        file.write(frame_line(count, FrameMetadata(
            frame.timestamp, frame.readings, _latency(frame.arrival, frame.timestamp),
            tracklets.tracklets if tracklets is not None else None,
            _latency(tracklets.arrival, tracklets.timestamp) if tracklets is not None else None,
            poses.poses if poses is not None else None,
            _latency(poses.arrival, frame.timestamp) if poses is not None else None)))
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
        """A camera's tracklet callback, the tracklets as the camera gave them: while recording, to the join.
        Tracklets found on the straightened image (the host detector's in -sim) are not a camera's, and stay out."""
        if self._taking_parts() and not cam_tracklets.straightened:
            self.recording_join.submit_tracklets(cam_tracklets)

    def expect_parts(self, cam_id: int, tracklets: bool, poses: bool) -> None:
        """Whether the camera sends tracklets and the app says per image whether it asked poses (`expect_poses`):
        said before a recording starts, so its first frame waits for them as every later one does."""
        self.recording_join.expect_parts(cam_id, tracklets, poses)

    def expect_poses(self, cam_id: int, timestamp: float, asked: bool) -> None:
        """Whether the pose model was asked poses for the camera's frame captured at `timestamp`: while
        recording, to the join, so a frame nobody asked poses for does not wait for them."""
        if self._taking_parts():
            self.recording_join.expect_poses(cam_id, timestamp, asked)

    def submit_poses(self, poses: FrameDict, arrival: float) -> None:
        """The RAW stage's poses as they came out, handed over at `arrival`: while recording, to the join, which packs them."""
        if self._taking_parts():
            self.recording_join.submit_poses(poses, arrival)

    def _taking_parts(self) -> bool:
        """The tracklets and poses are taken while recording and while it stops: the captures waiting for them
        when the recording stops are settled by those of the frames after it."""
        return self._get_state() in (RecState.REC, RecState.STOP)

    def _on_capture(self, capture: RecordedCapture) -> None:
        """A capture the join sent out, to the queue for the recorder's thread; dropped whole, and counted, while
        what waits for the encoders, here and in the writers, holds more than `HELD`."""
        writers: int = sum(w.queued_bytes for ws in self.recorders.values() for w in ws.values())
        with self._held_lock:
            if self._queued_bytes + writers + capture.nbytes > HELD:
                self._dropped += 1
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
