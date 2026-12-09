"""Converts recordings into today's layout (modules/recording/RECORDING.md), each into a folder of its name in
`--output`; the source is only read, and a recording whose output folder is there is skipped. It reads two layouts:

- hd_trio's version 1, per camera `<cam>_C_<chunk>.mp4` clips: its reader is hd_trio's (`apps/hd_trio/scripts/version_1.py`),
  its video stamped at `--fps`, a research recording's 23 with estimated capture times without it.
- Version 2 from before its tracks were split, known by its `readings` track: read here. The `readings` track becomes
  an `imu` track (tilt, roll) and a `sensor` track (exposure, ISO), and a `source` track (the recorded frame's chunk
  and number) where a frame recorded one; the tracklets' and players' boxes become `box_x, box_y, box_width,
  box_height`. Every other track, the captures' times and latencies and the pictures stay as they are, the pictures
  copied packet for packet with their timestamps.

Each picture's packets are checked against its source (`modules/recording/converter.py`), and each chunk's captures
and line tracks' samples are counted again after it is written. The machinery is in `modules/recording/converter.py`.

    python scripts/convert_recording.py SOURCE [SOURCE ...] --output FOLDER [--fps FPS]

A SOURCE is a recording's folder, or a folder of recordings.
"""
import logging
import shutil
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from apps.hd_trio.scripts import version_1  # noqa: E402
from modules.camera import (IMU_TRACK, PLAYERS_TRACK, SENSOR_TRACK, SOURCE_TRACK, TRACKLETS_TRACK,  # noqa: E402
                            CameraTrackCodec, TrackletTrackCodec)
from modules.recording import (ChunkFiles, ChunkInfo, ChunkWriter, ConvertError, LineTrack, Row, TrackHeader,  # noqa: E402
                               copy_picture, read_captures, read_info, read_line_samples, read_line_track, write_folder)
from modules.recording.chunk import HEADERS, HEADERS_SUFFIX, parse_name  # noqa: E402

logger = logging.getLogger(__name__)

READINGS: str = 'readings'          # the track a recording from before the split holds
READINGS_SOURCE: tuple[str, str] = ('source_chunk', 'source_frame')
OLD_BOX: tuple[str, ...] = ('x', 'y', 'width', 'height')
NEW_BOX: tuple[str, ...] = ('box_x', 'box_y', 'box_width', 'box_height')
TODAY: dict[str, TrackHeader] = {header.name: header for codec in (CameraTrackCodec(depth=False, source=True), TrackletTrackCodec(True))
                                 for header in codec.headers}


def before_split(folder: Path) -> bool:
    """A recording of version 2 from before its tracks were split: it holds a `readings` track."""
    return any(folder.glob(f'*_{READINGS}_*.csv'))


def is_recording(folder: Path) -> bool:
    return folder.is_dir() and (bool(version_1.find_clips(folder)) or before_split(folder))


def recordings(source: Path) -> list[Path]:
    """`source` where it is a recording, else its folders that are."""
    if is_recording(source):
        return [source]
    return sorted(folder for folder in source.iterdir() if is_recording(folder))


def chunks(folder: Path) -> list[ChunkFiles]:
    """Every camera's chunk of a version 2 recording, by its headers."""
    found: list[ChunkFiles] = []
    for path in sorted(folder.glob(f'*_{HEADERS}_*{HEADERS_SUFFIX}')):
        name: tuple[int, int] | None = parse_name(path.stem)
        if name is not None:
            found.append(ChunkFiles(folder, *name))
    return found


def split_headers(info: ChunkInfo, source: bool) -> list[TrackHeader]:
    """The chunk's tracks as today's producers name them, in their order: `readings` split, with `source` where a frame
    recorded one, and the tracklets' and players' columns renamed."""
    split: list[TrackHeader] = []
    for header in info.headers:
        if header.name == READINGS:
            split += [TODAY[IMU_TRACK], TODAY[SENSOR_TRACK]] + ([TODAY[SOURCE_TRACK]] if source else [])
        elif header.name in (TRACKLETS_TRACK, PLAYERS_TRACK):
            split.append(TODAY[header.name].with_info(header.info))
        else:
            split.append(header)
    return split


def renamed_box(row: Row) -> Row:
    return {NEW_BOX[OLD_BOX.index(column)] if column in OLD_BOX else column: value for column, value in row.items()}


def convert_chunk(files: ChunkFiles, output: Path) -> None:
    """One camera's chunk into the folder `output`: its rows split and renamed, its pictures copied. Raises
    ConvertError where a count differs from the source's."""
    info: ChunkInfo | None = read_info(files)
    if info is None:
        raise ConvertError(f'camera {files.cam_id} chunk {files.chunk} holds no headers')
    lines: dict[str, LineTrack] = {}
    for header in info.lines:
        track: LineTrack | None = read_line_track(files, header)
        if track is not None:
            lines[header.name] = track
    captures = read_captures(files).lines
    readings: LineTrack | None = lines.get(READINGS)
    source: bool = readings is not None and any(row.get(READINGS_SOURCE[0]) for line in captures for row in readings.rows(line.frame))
    headers: list[TrackHeader] = split_headers(info, source)
    target: ChunkFiles = ChunkFiles(output, files.cam_id, files.chunk)
    writer: ChunkWriter = ChunkWriter(target, info.fps, headers, info.info)
    try:
        for line in captures:
            rows: dict[str, list[Row]] = {}
            latencies: dict[str, float | None] = {}
            for name, latency in line.latencies.items():
                if name != READINGS:
                    latencies[name] = latency
                    if name in lines:
                        found: list[Row] = lines[name].rows(line.frame)
                        rows[name] = [renamed_box(row) for row in found] if name in (TRACKLETS_TRACK, PLAYERS_TRACK) else found
                    continue
                assert readings is not None
                read: list[Row] = readings.rows(line.frame)
                rows[IMU_TRACK] = [{'tilt': row.get('tilt'), 'roll': row.get('roll')} for row in read]
                rows[SENSOR_TRACK] = [{'exposure': row.get('exposure'), 'iso': row.get('iso')} for row in read]
                latencies[IMU_TRACK] = latencies[SENSOR_TRACK] = latency
                if source:
                    rows[SOURCE_TRACK] = [{'chunk': row[READINGS_SOURCE[0]], 'number': row[READINGS_SOURCE[1]]}
                                          for row in read if row.get(READINGS_SOURCE[0])]
                    latencies[SOURCE_TRACK] = latency
            writer.write(line.timestamp, rows, latencies, {header.name: header.info for header in info.pictures})
    finally:
        writer.close()
    if not captures:
        raise ConvertError(f'camera {files.cam_id} chunk {files.chunk} holds no capture')
    for header in info.pictures:
        if files.picture(header.name).is_file():
            copy_picture([files.picture(header.name)], target.picture(header.name))
    check_chunk(files, target, source)


def check_chunk(files: ChunkFiles, target: ChunkFiles, source: bool) -> None:
    """The converted chunk's captures and each line track's samples counted against the source's. Raises
    ConvertError where they differ."""
    if len(read_captures(target).lines) != len(read_captures(files).lines):
        raise ConvertError(f'camera {files.cam_id} chunk {files.chunk}: its captures differ')
    info: ChunkInfo | None = read_info(files)
    assert info is not None
    for header in info.lines:
        before: int = len(read_line_samples(files, header.name) or [])
        tracks: list[str] = [IMU_TRACK, SENSOR_TRACK] + ([SOURCE_TRACK] if source else []) if header.name == READINGS else [header.name]
        for track in tracks:
            after: int = len(read_line_samples(target, track) or [])
            if after != before:
                raise ConvertError(f'camera {files.cam_id} chunk {files.chunk}: {track} has {after} samples, {header.name} {before}')


def convert_split(folder: Path, part: Path) -> None:
    """A recording from before the split into the folder `part`, with the files beside its chunks (its markers)."""
    found: list[ChunkFiles] = chunks(folder)
    if not found:
        raise ConvertError(f'{folder} holds no chunk')
    for path in sorted(folder.iterdir()):
        if path.is_file() and parse_name(path.stem) is None:
            shutil.copy2(path, part / path.name)
    for files in found:
        convert_chunk(files, part)
        logger.info('%s camera %d chunk %d converted', folder.name, files.cam_id, files.chunk)


def convert(folder: Path, output: Path, fps: float | None = None) -> Path | None:
    """`folder`'s recording into `output / folder.name`; None where that is there already. Raises ConvertError, and
    leaves no output, where it cannot be converted."""
    target: Path = output / folder.name
    if target.exists():
        logger.info('%s is converted already', target)
        return None
    if version_1.find_clips(folder):
        return write_folder(target, lambda part: version_1.convert(folder, part, fps))
    if before_split(folder):
        if fps is not None:
            raise ConvertError(f'{folder.name} keeps its timestamps: --fps is for version 1')
        return write_folder(target, lambda part: convert_split(folder, part))
    raise ConvertError(f'{folder} is of no layout this converter reads')


def main() -> int:
    parser = ArgumentParser(description='Converts recordings into today\'s layout.')
    parser.add_argument('sources', nargs='+', type=Path, help='a recording\'s folder, or a folder of recordings')
    parser.add_argument('--output', type=Path, required=True, help='the folder the converted recordings go into')
    parser.add_argument('--fps', type=float, help='version 1: the rate its video and capture times are stamped at')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    converted, skipped, failed = 0, 0, 0
    for source in args.sources:
        for folder in recordings(source):
            try:
                if convert(folder, args.output, args.fps) is None:
                    skipped += 1
                else:
                    converted += 1
            except Exception:
                logger.exception('%s not converted', folder)
                failed += 1
    logger.info('%d converted, %d converted already, %d failed', converted, skipped, failed)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
