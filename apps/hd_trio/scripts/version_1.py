"""The reader of hd_trio's version 1 recordings for the converter (`scripts/convert_recording.py`): per camera
`<cam>_C_<chunk>.mp4` clips of 10 s, in v4 a `pose_<chunk>.h5` beside them. It writes per camera one `color` track
joined from its clips by stream copy (`modules/recording/converter.py`), an `imu` and a `sensor` track with an empty
row per frame, as a camera that reported nothing records (the old layout holds none), its captures and its headers.

Each camera keeps all its frames, and its video is stamped at a rate, frame i at i / fps. A research recording keeps
the rate asked of the cameras, `FPS`, and its capture times are estimated: a clip's frames spread evenly over its
`CHUNK_SECONDS`, the last clip's at the mean rate of the recording's full clips, in seconds from the recording's start;
the headers' `info` says how, with each clip's frame count and the start on the Unix clock (`RESEARCH_DATA.md`). A
recording stamped at another rate, as the test videos are at the system's own, has its capture times at i / fps too."""

import json
import logging
import re
import shutil
import time
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py

from modules.camera import COLOR_TRACK, IMU_TRACK, SENSOR_TRACK, CameraTrackCodec
from modules.recording import ChunkFiles, ChunkWriter, ConvertError, TrackHeader, copy_picture, read_stream
from modules.video import FFPROBE, run

from apps.hd_trio.research.provenance import commit

logger = logging.getLogger(__name__)

FPS: float = 23.0                   # the rate asked of the cameras, a research recording's video's
CHUNK_SECONDS: float = 10.0         # the old recorder's clip length, on one timer for every camera
ACCURACY_SECONDS: float = 0.2       # how far an estimated time may be off (deduction), worst in the first and last clip
SOURCE_LAYOUT: int = 1
TIMEOUT: float = 1800.0             # s one ffprobe call may take
CLIP: re.Pattern = re.compile(r'(\d+)_C_(\d+)\.mp4')
POSES: re.Pattern = re.compile(r'pose_(\d+)\.h5')
FOLDER_TIME: re.Pattern = re.compile(r'(\d{8})[-_](\d{6})')
UNIX_SINCE: float = 1e9             # a stamp past this is on the Unix clock (2001), not perf_counter's
MIRROR: bool = False                # the OAK-D's warp bakes its mirror in
STRAIGHTENED: bool = True           # and straightens on the device
KEPT_FILES: tuple[str, ...] = ('in_out.json',)      # copied beside the converted recording


class StartSource(IntEnum):
    """Where a recording's start on the Unix clock comes from: its first pose file, its folder's name, or nowhere."""
    POSE_H5 = 0
    FOLDER_NAME = 1
    UNKNOWN = 2


@dataclass(frozen=True)
class Clip:
    """One camera's clip: its file, its chunk (counted from the recording's first), its frames, the rate its file is
    tagged with, its codec's setup and its size."""
    path: Path
    chunk: int
    frames: int
    fps_tag: float
    extradata: str
    codec: str
    pix_fmt: str
    width: int
    height: int


def probe_clip(path: Path, chunk: int) -> Clip:
    """A clip's stream and its frames. Raises RuntimeError where ffprobe fails, ConvertError where it finds no video."""
    out: bytes = run(['-select_streams', 'v:0', '-show_entries',
                      'stream=codec_name,pix_fmt,width,height,r_frame_rate,extradata_hash', '-show_data_hash', 'MD5',
                      '-of', 'json', str(path)], timeout=TIMEOUT, command=FFPROBE)
    streams: list[dict[str, Any]] = json.loads(out).get('streams', [])
    if not streams:
        raise ConvertError(f'no video stream in {path.name}')
    stream: dict[str, Any] = streams[0]
    rate: str = str(stream.get('r_frame_rate', '0/1'))
    return Clip(path, chunk, len(read_stream(path).packets), float(Fraction(rate)) if not rate.endswith('/0') else 0.0,
                str(stream.get('extradata_hash', '')), str(stream.get('codec_name', '')), str(stream.get('pix_fmt', '')),
                int(stream['width']), int(stream['height']))


def find_clips(folder: Path) -> dict[int, dict[int, Path]]:
    """A recording's clips by camera and chunk number as named."""
    clips: dict[int, dict[int, Path]] = {}
    for path in folder.iterdir():
        match: re.Match | None = CLIP.fullmatch(path.name)
        if match is not None and path.is_file():
            clips.setdefault(int(match[1]), {})[int(match[2])] = path
    return clips


def recording_start(folder: Path) -> tuple[float | None, StartSource]:
    """The recording's start on the Unix clock and where it is from: the first `pose_<chunk>.h5` that holds one (to
    the millisecond), else the folder's name (to the second, on this computer's time zone), else none."""
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if POSES.fullmatch(path.name) is None:
            continue
        try:
            with h5py.File(path, 'r') as file:
                start: Any = file.attrs.get('recording_start')
        except OSError as e:
            logger.warning('%s does not read: %s', path, e)
            continue
        if start is not None and float(start) > UNIX_SINCE:
            return float(start), StartSource.POSE_H5
    match: re.Match | None = FOLDER_TIME.search(folder.name)
    if match is not None:
        try:
            return time.mktime(time.strptime(match[1] + match[2], '%Y%m%d%H%M%S')), StartSource.FOLDER_NAME
        except ValueError:
            pass
    return None, StartSource.UNKNOWN


def clip_times(clips: list[Clip], last_chunk: int, last_rate: float) -> list[float]:
    """Each frame's estimated capture time, s from the recording's start: a clip's frames spread evenly over its
    `CHUNK_SECONDS`, the last chunk's at `last_rate`."""
    times: list[float] = []
    for clip in clips:
        period: float = CHUNK_SECONDS / clip.frames if clip.chunk < last_chunk else 1.0 / last_rate
        times += [clip.chunk * CHUNK_SECONDS + i * period for i in range(clip.frames)]
    return times


def headers(clip: Clip) -> list[TrackHeader]:
    """The camera's tracks as its codec writes them, the color's info from its first clip."""
    info: dict[str, Any] = {'width': clip.width, 'height': clip.height, 'mirror': MIRROR, 'straightened': STRAIGHTENED,
                            'codec': clip.codec, 'pix_fmt': clip.pix_fmt}
    return [header.with_info(info) if header.name == COLOR_TRACK else header for header in CameraTrackCodec(depth=False).headers]


def convert(folder: Path, part: Path, fps: float | None = None) -> None:
    """`folder`'s recording into the folder `part`, its video stamped at `fps`, a research recording's `FPS` with
    estimated capture times without it. Raises ConvertError where it cannot be converted."""
    named: dict[int, dict[int, Path]] = find_clips(folder)
    if not named:
        raise ConvertError(f'{folder} holds no clip')
    first: int = min(chunk for chunks in named.values() for chunk in chunks)
    cameras: dict[int, list[Clip]] = {}
    skipped: list[str] = []
    for cam_id, chunks in sorted(named.items()):
        cameras[cam_id] = []
        for number, path in sorted(chunks.items()):
            try:
                clip: Clip = probe_clip(path, number - first)
            except (RuntimeError, ConvertError) as e:
                logger.warning('%s left out: %s', path, e)
                skipped.append(path.name)
                continue
            if clip.frames == 0:
                logger.warning('%s left out: no frames', path)
                skipped.append(path.name)
                continue
            cameras[cam_id].append(clip)
        if not cameras[cam_id]:
            raise ConvertError(f'camera {cam_id} has no clip that reads')
        if len({clip.extradata for clip in cameras[cam_id]}) > 1:
            raise ConvertError(f'camera {cam_id}\'s clips differ in their codec setup and cannot be joined by copy')

    estimated: bool = fps is None
    video_fps: float = FPS if fps is None else fps
    last_chunk: int = max(clip.chunk for clips in cameras.values() for clip in clips)
    full: list[Clip] = [clip for clips in cameras.values() for clip in clips if clip.chunk < last_chunk]
    last_rate: float = sum(clip.frames for clip in full) / (len(full) * CHUNK_SECONDS) if full else FPS
    start, start_from = recording_start(folder)
    any_clip: Clip = next(iter(cameras.values()))[0]
    timing: dict[str, Any] = (
        {'estimated': True, 'accuracy_seconds': ACCURACY_SECONDS, 'chunk_seconds': CHUNK_SECONDS,
         'method': 'each clip\'s frames spread evenly over its chunk_seconds; the last clip at last_chunk_fps',
         'last_chunk_fps': last_rate, 'last_chunk_fps_from': 'full clips' if full else 'the asked rate'}
        if estimated else {'estimated': False, 'method': 'frame i at i / video_fps s, as the video'})
    info: dict[str, Any] = {
        'converted_from': folder.name, 'source_layout': SOURCE_LAYOUT,
        'converter': 'scripts/convert_recording.py', 'commit': commit(),
        'start_unix': start, 'start_from': start_from.name,
        'timestamp': 'seconds from start_unix, estimated' if estimated else 'seconds from start_unix, frame i at i / video_fps',
        'timing': timing,
        'video_fps': video_fps, 'source_fps_tag': any_clip.fps_tag, 'measured_fps': last_rate,
        'cameras': {str(cam_id): {'frames': sum(clip.frames for clip in clips),
                                  'chunks': [{'chunk': clip.chunk, 'file': clip.path.name, 'frames': clip.frames,
                                              'fps': clip.frames / CHUNK_SECONDS if clip.chunk < last_chunk else None}
                                             for clip in clips]}
                    for cam_id, clips in cameras.items()},
        'skipped': skipped,
    }
    for cam_id, clips in cameras.items():
        files: ChunkFiles = ChunkFiles(part, cam_id, 0)
        copy_picture([clip.path for clip in clips], files.picture(COLOR_TRACK), video_fps)
        tracks: list[TrackHeader] = headers(clips[0])
        writer: ChunkWriter = ChunkWriter(files, video_fps, tracks, info)
        frames: int = sum(clip.frames for clip in clips)
        times: list[float] = clip_times(clips, last_chunk, last_rate) if estimated else [i / video_fps for i in range(frames)]
        try:
            for timestamp in times:
                writer.write(timestamp, {IMU_TRACK: [{}], SENSOR_TRACK: [{}]},
                             {COLOR_TRACK: None, IMU_TRACK: None, SENSOR_TRACK: None}, {COLOR_TRACK: tracks[0].info})
        finally:
            writer.close()
        logger.info('%s camera %d: %d frames from %d clips', folder.name, cam_id, writer.count, len(clips))
    for name in KEPT_FILES:
        if (folder / name).is_file():
            shutil.copy2(folder / name, part / name)
