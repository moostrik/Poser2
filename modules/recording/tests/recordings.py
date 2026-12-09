"""What the recording tests share: frames, tracklets and poses to record with the producers' codecs, a recorder and a
player set up for the tests, a recording made in a folder, one of several chunks, and what a player hands over,
decoded."""

import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from modules import video
from modules.camera import (CAMERA_TRACK, CameraFrame, CameraTracklet, CameraTracklets, CameraTrackCodec, ImuReading, SensorReading,
                            FrameType, TrackingStatus, TrackletTrackCodec)
from modules.perception import PoseItem, PoseTrackCodec
from modules.pose import BBox, Frame, FrameDict, Points2D
from modules.recording import Capture, ChunkFiles, Player, PlayerSettings, Recorder, RecorderSettings, \
    TrackCodec, TrackHeader
from modules.recording.recorder import RecState
from modules.utils import Rect


LENS: list[list[float]] = [[538.0, 0.0, 450.0], [0.0, 538.0, 360.0], [0.0, 0.0, 1.0]]

# The producers: a camera without depth and with it, its tracklets, and the poses
CAMERA: CameraTrackCodec = CameraTrackCodec(depth=False)
DEPTH_CAMERA: CameraTrackCodec = CameraTrackCodec(depth=True)
TRACKLETS: TrackletTrackCodec = TrackletTrackCodec(players=False)
POSES: PoseTrackCodec = PoseTrackCodec()


def headers(codecs: list[TrackCodec]) -> list[TrackHeader]:
    """The tracks of the producers, as an app hands them to the player."""
    return [header for codec in codecs for header in codec.headers]


def records(codecs: list[TrackCodec], codec: video.ClipCodec = video.ClipCodec.H264,
            hardware: video.Hardware = video.Hardware.iGPU) -> bool:
    """`hardware`'s trial passes for every picture track of `codecs`, in the format the tests' recorder writes it."""
    return video.available() and all(
        video.picture_encoder_works(header.pixel_format, header.fidelity, hardware,
                                    header.quality if header.fidelity == video.Fidelity.LOSSY else 0, codec)
        for header in headers(codecs) if header.pixel_format is not None and header.fidelity is not None)


IGPU_RECORDS: bool = records([DEPTH_CAMERA])      # the camera's color, depth and confidence

# The encodes a recorder writes in: each codec on the iGPU and on the CPU
ENCODES: list[tuple[video.ClipCodec, video.Hardware]] = [(codec, hardware) for codec in (video.ClipCodec.H264, video.ClipCodec.HEVC)
                                                         for hardware in (video.Hardware.iGPU, video.Hardware.CPU)]


def video_frame(i: int, timestamp: float | None = None) -> CameraFrame:
    """Frame `i`, captured at `i` s unless given."""
    t: float = float(i) if timestamp is None else timestamp
    return CameraFrame(0, FrameType.VIDEO, np.full((720, 896, 3), i % 255, np.uint8), t, imu=ImuReading(-30.0 + i, 1.0), sensor=SensorReading(1000, 100),
                       intrinsics=LENS, arrival=t + 0.01, straightened=False)


POINTS: np.ndarray = np.tile(np.array([[0.25, 0.5, 0.9]], dtype=np.float32), (17, 1))


BOX: Rect = Rect(0.1, 0.2, 0.3, 0.4)


def poses(timestamp: float, cam_id: int = 0) -> FrameDict:
    """The RAW stage's poses of the camera's frame captured at `timestamp`: one player, track 3, at `BOX` with
    `POINTS`."""
    frame = Frame(track_id=3, cam_id=cam_id, timestamp=timestamp,
                  features={BBox: BBox.from_rect(BOX), Points2D: Points2D(values=POINTS[:, :2].copy(), scores=POINTS[:, 2].copy())})
    return {3: frame}


def pose_item(timestamp: float, cam_id: int = 0) -> PoseItem:
    """An image set's poses as the pose set callback hands them: `poses` of one camera."""
    return poses(timestamp, cam_id), {cam_id: timestamp}


def tracklets(timestamp: float) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=0, id=1, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=1, timestamp=timestamp)
    return CameraTracklets(0, timestamp, [tracklet], arrival=timestamp + 0.033, straightened=True)


def depth_frame(value: int, timestamp: float, confidence: int = 255, cam_id: int = 0,
                size: tuple[int, int] = (374, 300)) -> CameraFrame:
    """A camera's depth frame of `value` mm, with a confidence of `confidence`."""
    return CameraFrame(cam_id, FrameType.DEPTH, np.full(size[::-1], value, np.uint16), timestamp, arrival=timestamp + 0.02,
                       confidence=np.full(size[::-1], confidence, np.uint8), straightened=False)


def files(folder: Path, chunk: int = 0, cam_id: int = 0) -> ChunkFiles:
    """A camera's chunk of a recording's folder."""
    return ChunkFiles(folder, cam_id, chunk)


def stream_packets(path: Path) -> list[tuple[int, bool]]:
    """A picture track's file as its packets in stored order: each one's time stamp and whether it is a keyframe."""
    args = ['-select_streams', 'v:0', '-show_entries', 'packet=pts,flags', '-of', 'csv=p=0', str(path)]
    out, _ = video.popen(args, subprocess.DEVNULL, subprocess.PIPE, command=video.FFPROBE).communicate(timeout=20)
    return [(int(line.split(',')[0]), 'K' in line) for line in out.decode().split()]


def stream_images(path: Path, pixel_format: video.PixelFormat = video.PixelFormat.GRAY) -> list[np.ndarray]:
    """A picture track's file decoded by ffmpeg, as its frames."""
    images: list[np.ndarray] = []
    reader = video.StreamReader(0, lambda image, _i: images.append(image.copy()), False, fps=1000.0,
                                pixel_format=pixel_format)
    reader.load(str(path))
    while not reader.is_loaded():
        time.sleep(0.01)
    reader.play()
    while reader.is_playing():
        time.sleep(0.01)
    reader.join()
    return images


def stream_frames(path: Path) -> int:
    """The frames actually stored in a picture track's file."""
    return video.probe(str(path)).frames


def codec_tag(path: Path) -> str:
    """A picture track's file's codec tag (`avc1`, `hvc1`)."""
    args = ['-select_streams', 'v:0', '-show_entries', 'stream=codec_tag_string', '-of', 'csv=p=0', str(path)]
    out, _ = video.popen(args, subprocess.DEVNULL, subprocess.PIPE, command=video.FFPROBE).communicate(timeout=20)
    return out.decode().strip()


def recorder(codecs: list[TrackCodec], temp: str = 'temp', output: str = 'out', data_path: str = '',
             keyframe_interval: int = 1, codec: video.ClipCodec = video.ClipCodec.H264,
             hardware: video.Hardware = video.Hardware.iGPU) -> Recorder:
    """A recorder of one camera of `codecs`' tracks, in `codec` on `hardware`."""
    settings = RecorderSettings()
    settings.video_encoder = hardware
    settings.video_codec = codec
    settings.temp_path = temp
    settings.output_path = output
    settings.fps = 60.0
    settings.keyframe_interval = keyframe_interval
    rec = Recorder(settings, 1, codecs, data_path)
    join = rec.recording_join
    join._queue = lambda kind, value: join._run((kind, value))     # the tests match the items on their own thread, the join's work as it is
    return rec


def cam_frame(cam_id: int, value: int, timestamp: float, straightened: bool = False) -> CameraFrame:
    """A small color frame of a camera, its pixels `value`, captured at `timestamp`, `straightened` when delivered."""
    return CameraFrame(cam_id, FrameType.VIDEO, np.full((240, 320, 3), value, np.uint8), timestamp, imu=ImuReading(0.0, 1.0), sensor=SensorReading(1000, 100),
                       intrinsics=LENS, arrival=timestamp + 0.01, mirror=not straightened, straightened=straightened)


def cam_tracklets(cam_id: int, timestamp: float, straightened: bool = True) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=cam_id, id=1, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=1, timestamp=timestamp)
    return CameraTracklets(cam_id, timestamp, [tracklet], arrival=timestamp + 0.033, straightened=straightened)


def record(root: Path, codecs: list[TrackCodec], num_cams: int, feed: Callable[[Recorder], None], name: str = '',
           codec: video.ClipCodec = video.ClipCodec.H264, hardware: video.Hardware = video.Hardware.iGPU) -> Path:
    """A recording in `root`'s recordings of `codecs`' tracks, of what `feed` hands the recorder, in `codec` on
    `hardware`; its folder."""
    settings = RecorderSettings()
    settings.video_encoder = hardware
    settings.video_codec = codec
    settings.temp_path = str(root / 'temp')
    settings.output_path = 'recordings'
    settings.fps = 60.0
    settings.keyframe_interval = 1
    settings.name = name                # two recordings in one second have their own folders
    rec = Recorder(settings, num_cams, codecs, str(root))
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


def record_chunks(root: Path, codecs: list[TrackCodec], num_cams: int, feeds: list[Callable[[Recorder], None]]) -> Path:
    """A recording of chunks, as an old recording holds them: each feed recorded on its own, its files moved into the
    first one's folder as the next chunk; its folder."""
    folders: list[Path] = [record(root, codecs, num_cams, feed, name=f'chunk{k}') for k, feed in enumerate(feeds)]
    for k, folder in enumerate(folders[1:], start=1):
        for path in folder.iterdir():
            path.rename(folders[0] / path.name.replace(path.stem, f'{path.stem[:-3]}{k:03d}'))
        folder.rmdir()
    return folders[0]


def player(root: Path, num_cams: int, needs: list[TrackHeader] | None = None, nv12: bool = False,
           back_buffer: float = 0.0) -> Player:
    """A player of `root`'s recordings that plays the tracks `needs`, the camera's with depth for None; with
    `back_buffer` s, its back buffer on."""
    settings = PlayerSettings()
    settings.video_decoder = video.Hardware.iGPU
    settings.video_path = 'recordings'
    settings.fps = 120.0
    settings.back_buffer = back_buffer > 0.0
    settings.back_buffer_length = back_buffer if back_buffer > 0.0 else settings.back_buffer_length
    return Player(settings, num_cams, needs if needs is not None else DEPTH_CAMERA.headers, str(root), nv12=nv12)


# What a player hands over, decoded by the camera's codec: (cam, kind, pixel value, recorded capture, capture on the
# play's clock, the capture)
Played = tuple[int, FrameType, int, float | None, float, Capture]


def recorded_time(capture: Capture) -> float | None:
    """A capture's recorded capture time, from its tilt and roll; None for a clip without them."""
    sample = capture.lines.get(CAMERA_TRACK)
    return sample.timestamp if sample is not None else None


def collect(play: Player, out: list[Played], codec: CameraTrackCodec = DEPTH_CAMERA) -> None:
    def on_capture(capture: Capture) -> None:
        for frame in codec.decode(capture):
            image: np.ndarray = frame.image
            value: Any = np.median(image[..., 0] if image.ndim == 3 else image)
            out.append((capture.cam_id, frame.kind, int(value), recorded_time(capture), capture.timestamp, capture))
    play.add_capture_callback(on_capture)


FPS: float = 60.0
SPLIT: int = 30          # frames per camera before the split
COUNT: int = 60
