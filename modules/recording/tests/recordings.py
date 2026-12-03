"""What the recording tests share: frames, tracklets and poses to record, a recorder and a player
set up for the tests, and a recording made in a folder."""

import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

from modules import video
from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, ClipFrame, FrameReadings, FrameType, TrackingStatus
from modules.pose import BBox, Frame, FrameDict, Points2D
from modules.recording import Container, FrameMetadata, Track, Player, PlayerSettings, Recorder, RecorderSettings, ChunkSettings
from modules.recording.recorder import RecState
from modules.utils import Rect


LENS: list[list[float]] = [[538.0, 0.0, 450.0], [0.0, 538.0, 360.0], [0.0, 0.0, 1.0]]


def video_frame(i: int, timestamp: float | None = None) -> CameraFrame:
    """Frame `i`, captured at `i` s unless given."""
    t: float = float(i) if timestamp is None else timestamp
    return CameraFrame(0, FrameType.VIDEO, np.full((720, 896, 3), i % 255, np.uint8), t, readings=FrameReadings(-30.0 + i, 1.0, 1000, 100),
                       intrinsics=LENS, arrival=t + 0.01, straightened=False)


POINTS: np.ndarray = np.tile(np.array([[0.25, 0.5, 0.9]], dtype=np.float32), (17, 1))


BOX: Rect = Rect(0.1, 0.2, 0.3, 0.4)


def poses(timestamp: float, cam_id: int = 0) -> FrameDict:
    """The RAW stage's poses of the camera's frame captured at `timestamp`: one player, track 3, at `BOX` with
    `POINTS`."""
    frame = Frame(track_id=3, cam_id=cam_id, timestamp=timestamp,
                  features={BBox: BBox.from_rect(BOX), Points2D: Points2D(values=POINTS[:, :2].copy(), scores=POINTS[:, 2].copy())})
    return {3: frame}


def tracklets(timestamp: float) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=0, id=1, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=1, timestamp=timestamp)
    return CameraTracklets(0, timestamp, [tracklet], arrival=timestamp + 0.033, straightened=True)


def depth_frame(value: int, timestamp: float, confidence: int = 255, cam_id: int = 0,
                size: tuple[int, int] = (374, 300)) -> CameraFrame:
    """A camera's depth frame of `value` mm, with a confidence of `confidence`."""
    return CameraFrame(cam_id, FrameType.DEPTH, np.full(size[::-1], value, np.uint16), timestamp,
                       confidence=np.full(size[::-1], confidence, np.uint8), straightened=False)


def stream_packets(path: Path, stream: int) -> list[tuple[int, bool]]:
    """One stream of a chunk as its packets in stored order: each one's time stamp and whether it is a keyframe."""
    args = ['-select_streams', f'v:{stream}', '-show_entries', 'packet=pts,flags', '-of', 'csv=p=0', str(path)]
    out, _ = video.popen(args, subprocess.DEVNULL, subprocess.PIPE, command=video.FFPROBE).communicate(timeout=20)
    return [(int(line.split(',')[0]), 'K' in line) for line in out.decode().split()]


def stream_images(path: Path, stream: int) -> list[np.ndarray]:
    """One gray stream of a chunk, decoded by ffmpeg, as its frames."""
    images: list[np.ndarray] = []
    reader = video.StreamReader(0, 'gray', lambda _c, _t, image, _chunk, _i: images.append(image.copy()), False, fps=1000.0,
                                stream=stream)
    reader.load(str(path), 0)
    while not reader.is_loaded():
        time.sleep(0.01)
    reader.play()
    while reader.is_playing():
        time.sleep(0.01)
    reader.join()
    return images


def recorder(tracks: list[Track], temp: str = 'temp', output: str = 'out', data_path: str = '', keyframe_interval: int = 1,
             chunks: bool = False) -> Recorder:
    """A recorder of one camera; `chunks`, cutting its recordings into chunks."""
    settings = RecorderSettings()
    settings.video_encoder = video.Hardware.iGPU
    settings.temp_path = temp
    settings.output_path = output
    settings.fps = 60.0
    settings.keyframe_interval = keyframe_interval
    rec = Recorder(settings, 1, data_path, depth=Track.DEPTH in tracks, chunks=ChunkSettings() if chunks else None)
    rec.recording_join._queue = rec.recording_join._take       # the tests match the items on their own thread, the join's work as it is
    return rec


def stream_frames(path: Path, stream: int) -> int:
    """The frames actually stored in one stream of a chunk."""
    return video.probe(str(path), stream).frames


def cam_frame(cam_id: int, value: int, timestamp: float, straightened: bool = False) -> CameraFrame:
    """A small color frame of a camera, its pixels `value`, captured at `timestamp`, `straightened` when delivered."""
    return CameraFrame(cam_id, FrameType.VIDEO, np.full((240, 320, 3), value, np.uint8), timestamp, readings=FrameReadings(0.0, 1.0, 1000, 100),
                       intrinsics=LENS, arrival=timestamp + 0.01, straightened=straightened)


def cam_tracklets(cam_id: int, timestamp: float, straightened: bool = True) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=cam_id, id=1, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=1, timestamp=timestamp)
    return CameraTracklets(cam_id, timestamp, [tracklet], arrival=timestamp + 0.033, straightened=straightened)


def record(root: Path, tracks: list[Track], num_cams: int, feed: Callable[[Recorder], None], name: str = '',
           container: Container = Container.MKV, codec: video.ClipCodec = video.ClipCodec.H264,
           expect: tuple[bool, bool] | tuple[bool, bool, bool] | None = None, chunks: bool = False) -> Path:
    """A recording in `root`'s recordings, of what `feed` hands the recorder; its folder. `expect`: each camera's
    tracklet, pose and player tracks, said before it starts (`Recorder.expect_tracks`); `chunks`, cut into chunks."""
    settings = RecorderSettings()
    settings.container = container
    settings.video_encoder = video.Hardware.iGPU
    settings.video_codec = codec
    settings.temp_path = str(root / 'temp')
    settings.output_path = 'recordings'
    settings.fps = 60.0
    settings.keyframe_interval = 1
    settings.name = name                # two recordings in one second have their own folders
    rec = Recorder(settings, num_cams, str(root), depth=Track.DEPTH in tracks, chunks=ChunkSettings() if chunks else None)
    if expect is not None:
        for c in range(num_cams):
            rec.expect_tracks(c, *expect)
    before = set((root / 'recordings').iterdir()) if (root / 'recordings').is_dir() else set()
    rec.start()
    try:
        rec.settings.start = True
        deadline = time.perf_counter() + 5.0
        while rec._get_state() != RecState.REC and time.perf_counter() < deadline:
            time.sleep(0.01)
        feed(rec)
        rec.settings.stop = True
        while rec._get_state() != RecState.IDLE and time.perf_counter() < deadline + 20.0:
            time.sleep(0.01)
    finally:
        rec.stop()
    folders = set((root / 'recordings').iterdir()) - before
    assert len(folders) == 1
    return folders.pop()


def player(root: Path, num_cams: int, tracks: list[Track] | None = None) -> Player:
    """A player of `root`'s recordings that plays `tracks`, every track for None."""
    settings = PlayerSettings()
    settings.video_decoder = video.Hardware.iGPU
    settings.video_path = 'recordings'
    settings.fps = 120.0
    return Player(settings, num_cams, tracks if tracks is not None else list(Track), str(root))


# What a player hands over: (cam, kind, pixel value, recorded capture, capture on the play's clock, metadata)
Played = tuple[int, FrameType, int, float | None, float | None, FrameMetadata | None]


def clip_metadata(clip: ClipFrame) -> FrameMetadata | None:
    """The metadata recorded with a clip frame."""
    return clip.metadata if isinstance(clip.metadata, FrameMetadata) else None


def collect(play: Player, out: list[Played]) -> None:
    def on_clip(clip: ClipFrame) -> None:
        metadata: FrameMetadata | None = clip_metadata(clip)
        image: np.ndarray = clip.image
        out.append((clip.cam_id, clip.kind, int(np.median(image[..., 0] if image.ndim == 3 else image)),
                    metadata.timestamp if metadata else None, clip.timestamp, metadata))
    play.add_frame_callback(on_clip)


FPS: float = 60.0
SPLIT: int = 30          # frames per camera before the split
COUNT: int = 60
