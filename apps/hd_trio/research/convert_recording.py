"""Converts an hd_trio research recording of the old layout (version 1: per camera `<cam>_C_<chunk>.mp4` clips of
10 s; in v4 a `pose_<chunk>.h5` beside them) into a recording of today's layout (version 2) in a new folder of the same
name: per camera one `color` track joined from its clips, its captures and its headers. The source is only read.

The pictures are copied packet for packet and only their timestamps are rewritten, to `FPS`; every packet of the
output is compared with the clips'. Each camera keeps all its frames. A clip's frames are spread evenly over its
`CHUNK_SECONDS`, the last clip's at the mean rate of the recording's full clips: the captures' times are estimated,
in seconds from the recording's start, and the headers' `info` says how, with each clip's frame count and the start
on the Unix clock (`RESEARCH_DATA.md`). A recording whose output folder exists is skipped.

    python -m apps.hd_trio.research.convert_recording SOURCE [SOURCE ...] --output FOLDER

A SOURCE is a recording's folder, or a folder of recordings.
"""

import json
import logging
import re
import shutil
import time
from argparse import ArgumentParser
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from pathlib import Path
from typing import Any

import h5py

from modules.camera import COLOR_TRACK
from modules.recording import CaptureRole, ChunkFiles, ChunkWriter, TrackHeader, picture_header
from modules.video import FFPROBE, Fidelity, PixelFormat, run

from .provenance import commit

logger = logging.getLogger(__name__)

FPS: float = 23.0                   # the rate asked of the cameras, and the joined video's
CHUNK_SECONDS: float = 10.0         # the old recorder's clip length, on one timer for every camera
ACCURACY_SECONDS: float = 0.2       # how far an estimated time may be off (deduction), worst in the first and last clip
SOURCE_LAYOUT: int = 1
TIMEOUT: float = 1800.0             # s one ffmpeg or ffprobe call may take
PART: str = '.part'                 # a folder being written; renamed when it is whole
CLIP: re.Pattern = re.compile(r'(\d+)_C_(\d+)\.mp4')
POSES: re.Pattern = re.compile(r'pose_(\d+)\.h5')
FOLDER_TIME: re.Pattern = re.compile(r'(\d{8})[-_](\d{6})')
UNIX_SINCE: float = 1e9             # a stamp past this is on the Unix clock (2001), not perf_counter's
MIRROR: bool = False                # the OAK-D's warp bakes its mirror in
STRAIGHTENED: bool = True           # and straightens on the device


class StartSource(IntEnum):
    """Where a recording's start on the Unix clock comes from: its first pose file, its folder's name, or nowhere."""
    POSE_H5 = 0
    FOLDER_NAME = 1
    UNKNOWN = 2


class ConvertError(Exception):
    """A recording that is not converted, with why."""


@dataclass(frozen=True)
class Clip:
    """One camera's clip: its file, its chunk (counted from the recording's first), its packets' MD5s (one per frame),
    the rate its file is tagged with, its codec's setup and its size."""
    path: Path
    chunk: int
    hashes: tuple[str, ...]
    fps_tag: float
    extradata: str
    codec: str
    pix_fmt: str
    width: int
    height: int

    @property
    def frames(self) -> int:
        return len(self.hashes)


def ffprobe_json(path: Path, entries: str) -> dict[str, Any]:
    out: bytes = run(['-select_streams', 'v:0', '-show_data_hash', 'MD5', '-show_entries', entries, '-of', 'json', str(path)],
                     timeout=TIMEOUT, command=FFPROBE)
    return json.loads(out)


def packet_hashes(path: Path) -> list[str]:
    """The MD5 of each video packet's data, in file order."""
    return [str(packet['data_hash']) for packet in ffprobe_json(path, 'packet=data_hash').get('packets', [])]


def probe_clip(path: Path, chunk: int) -> Clip:
    """A clip's packets and stream. Raises RuntimeError where ffprobe fails or finds no video."""
    values: dict[str, Any] = ffprobe_json(path, 'packet=data_hash:stream=codec_name,pix_fmt,width,height,r_frame_rate,extradata_hash')
    streams: list[dict[str, Any]] = values.get('streams', [])
    if not streams:
        raise RuntimeError(f'no video stream in {path.name}')
    stream: dict[str, Any] = streams[0]
    rate: str = str(stream.get('r_frame_rate', '0/1'))
    return Clip(path, chunk, tuple(str(packet['data_hash']) for packet in values.get('packets', [])),
                float(Fraction(rate)) if not rate.endswith('/0') else 0.0, str(stream.get('extradata_hash', '')),
                str(stream.get('codec_name', '')), str(stream.get('pix_fmt', '')), int(stream['width']), int(stream['height']))


def find_clips(folder: Path) -> dict[int, dict[int, Path]]:
    """A recording's clips by camera and chunk number as named."""
    clips: dict[int, dict[int, Path]] = {}
    for path in folder.iterdir():
        match: re.Match | None = CLIP.fullmatch(path.name)
        if match is not None and path.is_file():
            clips.setdefault(int(match[1]), {})[int(match[2])] = path
    return clips


def recordings(source: Path) -> list[Path]:
    """`source` where it holds clips, else its folders that do."""
    if find_clips(source):
        return [source]
    return sorted(folder for folder in source.iterdir() if folder.is_dir() and find_clips(folder))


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


def concat_list(paths: list[Path]) -> str:
    """ffmpeg's concat list of `paths`."""
    return ''.join("file '" + path.resolve().as_posix().replace("'", "'\\''") + "'\n" for path in paths)


def join_clips(clips: list[Clip], output: Path) -> None:
    """The clips into one `.mp4` by stream copy, their timestamps rewritten to `FPS` with B-frames kept in order, and
    every packet checked against the clips'. Raises ConvertError where they differ."""
    listing: Path = output.with_suffix('.txt')
    listing.write_text(concat_list([clip.path for clip in clips]), encoding='utf-8')
    timestamps: str = ('setts=dts=N-(STARTPTS-STARTDTS)/DURATION:pts=N+(PTS-DTS-STARTPTS+STARTDTS)/DURATION'
                       f':duration=1:time_base=1/{FPS:g}')
    try:
        run(['-y', '-f', 'concat', '-safe', '0', '-auto_convert', '0', '-i', str(listing), '-map', '0:v:0', '-c', 'copy',
             '-bsf:v', timestamps, '-video_track_timescale', f'{FPS:g}', '-tag:v', 'avc1', '-movflags', '+faststart', str(output)],
            timeout=TIMEOUT)
    except RuntimeError as e:
        raise ConvertError(f'{output.name} not joined: {e}') from e
    finally:
        listing.unlink(missing_ok=True)
    expected: list[str] = [h for clip in clips for h in clip.hashes]
    if packet_hashes(output) != expected:
        raise ConvertError(f'{output.name}: its packets differ from its clips\'')


def color_header(clip: Clip) -> TrackHeader:
    return picture_header(COLOR_TRACK, CaptureRole.COMPLETES, PixelFormat.COLOR, Fidelity.LOSSY).with_info(
        {'width': clip.width, 'height': clip.height, 'mirror': MIRROR, 'straightened': STRAIGHTENED,
         'codec': clip.codec, 'pix_fmt': clip.pix_fmt})


def convert(folder: Path, output_parent: Path) -> Path | None:
    """`folder`'s recording into `output_parent / folder.name`; None where that exists already. Raises ConvertError,
    and leaves no output, where it cannot be converted."""
    target: Path = output_parent / folder.name
    if target.exists():
        logger.info('%s is converted already', target)
        return None
    part: Path = output_parent / (folder.name + PART)
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    try:
        _convert(folder, part)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    part.rename(target)
    return target


def _convert(folder: Path, part: Path) -> None:
    named: dict[int, dict[int, Path]] = find_clips(folder)
    first: int = min(chunk for chunks in named.values() for chunk in chunks)
    cameras: dict[int, list[Clip]] = {}
    skipped: list[str] = []
    for cam_id, chunks in sorted(named.items()):
        cameras[cam_id] = []
        for number, path in sorted(chunks.items()):
            try:
                clip: Clip = probe_clip(path, number - first)
            except RuntimeError as e:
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

    last_chunk: int = max(clip.chunk for clips in cameras.values() for clip in clips)
    full: list[Clip] = [clip for clips in cameras.values() for clip in clips if clip.chunk < last_chunk]
    last_rate: float = sum(clip.frames for clip in full) / (len(full) * CHUNK_SECONDS) if full else FPS
    start, start_from = recording_start(folder)
    any_clip: Clip = next(iter(cameras.values()))[0]
    info: dict[str, Any] = {
        'converted_from': folder.name, 'source_layout': SOURCE_LAYOUT,
        'converter': 'apps/hd_trio/research/convert_recording.py', 'commit': commit(),
        'start_unix': start, 'start_from': start_from.name,
        'timestamp': 'seconds from start_unix, estimated',
        'timing': {'estimated': True, 'accuracy_seconds': ACCURACY_SECONDS, 'chunk_seconds': CHUNK_SECONDS,
                   'method': 'each clip\'s frames spread evenly over its chunk_seconds; the last clip at last_chunk_fps',
                   'last_chunk_fps': last_rate, 'last_chunk_fps_from': 'full clips' if full else 'the asked rate'},
        'video_fps': FPS, 'source_fps_tag': any_clip.fps_tag, 'measured_fps': last_rate,
        'cameras': {str(cam_id): {'frames': sum(clip.frames for clip in clips),
                                  'chunks': [{'chunk': clip.chunk, 'file': clip.path.name, 'frames': clip.frames,
                                              'fps': clip.frames / CHUNK_SECONDS if clip.chunk < last_chunk else None}
                                             for clip in clips]}
                    for cam_id, clips in cameras.items()},
        'skipped': skipped,
    }
    for cam_id, clips in cameras.items():
        files: ChunkFiles = ChunkFiles(part, cam_id, 0)
        join_clips(clips, files.picture(COLOR_TRACK))
        header: TrackHeader = color_header(clips[0])
        writer: ChunkWriter = ChunkWriter(files, FPS, [header], info)
        try:
            for timestamp in clip_times(clips, last_chunk, last_rate):
                writer.write(timestamp, {}, {COLOR_TRACK: None}, {COLOR_TRACK: header.info})
        finally:
            writer.close()
        logger.info('%s camera %d: %d frames from %d clips', folder.name, cam_id, writer.count, len(clips))


def main() -> None:
    parser = ArgumentParser(description='Converts hd_trio research recordings of the old layout into today\'s.')
    parser.add_argument('sources', nargs='+', type=Path, help='a recording\'s folder, or a folder of recordings')
    parser.add_argument('--output', type=Path, required=True, help='the folder the converted recordings go into')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    converted, skipped, failed = 0, 0, 0
    for source in args.sources:
        for folder in recordings(source):
            try:
                if convert(folder, args.output) is None:
                    skipped += 1
                else:
                    converted += 1
            except Exception:
                logger.exception('%s not converted', folder)
                failed += 1
    logger.info('%d converted, %d converted already, %d failed', converted, skipped, failed)


if __name__ == '__main__':
    main()
