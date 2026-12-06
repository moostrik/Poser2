"""One recorded chunk of a camera: its picture tracks, its line tracks and its captures, as one `.mkv` or as the
picture track's `.mp4` with the lines beside it (`Container`).

The tracks are recorded apart, in the temp folder, `<cam>_<track>_<chunk>`, and for a `.mkv` merged by stream copy when
the chunk ends: each picture track a stream titled by its track's name, each line track a jsonl attached under
`<track>.jsonl`, the headers in the file's tags. Beside an `.mp4` chunk's clip each line track is
`<cam>_<track>_<chunk>.jsonl`.

A line track's file holds its header on the first line, then one line per sample: its capture time, its latency and
its value; a sample that never came is absent. The recorder's own line track, `captures`, holds the chunk's info (the
layout's version, the fps and the picture tracks' headers) on its first line, then one line per capture: its frame
number in the pictures, its capture time and the latency of each picture track that came (absent: never came; null:
none recorded). A sample's capture time is its capture's, so the lines and the pictures
match by time.

`VERSION` is the layout's number, in the info line, the headers' lines and the tags. A clip without metadata is
version 1 and holds no number; metadata of another version is refused (`scripts/convert_recording.py` converts version
2)."""

import json
import logging
import math
import shutil
import subprocess
import time
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, overload

from modules.video import popen, read_attachment

from .track import LineSample, TrackHeader, TrackKind

logger = logging.getLogger(__name__)

VERSION: int = 3        # the layout written; a field added keeps it, a field whose meaning changes raises it

LINE_MIMETYPE: str = 'application/x-ndjson'
LINE_SUFFIX: str = '.jsonl'
PICTURE_SUFFIX: str = '.mkv'        # a picture track's file while the chunk is recorded, but an `.mp4` chunk's clip
CAPTURES: str = 'captures'          # the recorder's own line track


class Container(Enum):
    """The file a chunk ends as: one `.mkv` of its tracks, or its one picture track as an `.mp4` any player plays, with
    its line tracks beside it."""
    MKV = '.mkv'
    MP4 = '.mp4'


def make_track_name(cam_id: int, track: str, chunk: int, suffix: str) -> str:
    """A track's file while the chunk is recorded; an `.mp4` chunk's clip and the lines beside it."""
    return f"{cam_id}_{track}_{chunk:03d}{suffix}"


def make_chunk_name(cam_id: int, chunk: int) -> str:
    """The one file an `.mkv` chunk ends as."""
    return f"{cam_id}_{chunk:03d}.mkv"


def attachment_name(track: str) -> str:
    """A line track's file name, attached to an `.mkv` chunk."""
    return f"{track}{LINE_SUFFIX}"


def parse_name(stem: str) -> tuple[int, int] | None:
    """The camera and the chunk number of a chunk's file name, `<cam>_<chunk>` or `<cam>_<track>_<chunk>`; None for
    another name."""
    parts: list[str] = stem.split('_')
    if len(parts) < 2 or not (parts[0].isdigit() and parts[-1].isdigit()) or (len(parts) > 2 and not all(parts[1:-1])):
        return None
    return int(parts[0]), int(parts[-1])


def track_of(stem: str) -> str | None:
    """The track of a `<cam>_<track>_<chunk>` file name; None for a chunk's own name or another."""
    parts: list[str] = stem.split('_')
    return '_'.join(parts[1:-1]) if len(parts) > 2 and parse_name(stem) is not None else None


def make_folder_name(name: str = "", parent: Path | None = None) -> str:
    """A recording's folder: its start time, and its name; with a counter when `parent` has that folder already."""
    folder = time.strftime("%Y%m%d-%H%M%S")
    if name:
        folder += f"_{name}"
    if parent is None or not (parent / folder).exists():
        return folder
    count: int = 2
    while (parent / f"{folder}-{count}").exists():
        count += 1
    return f"{folder}-{count}"


class RefusedError(Exception):
    """A chunk that does not play: nothing of it is read."""


class VersionError(RefusedError):
    """A chunk of another version than this reader's, or with metadata and no version."""


def _check_version(values: dict) -> None:
    """Refuses an info line's, a header line's or the tags' values of another version than this reader's."""
    version: int | None = values.get('version')
    if version is None:
        raise VersionError('the chunk has metadata and no version: scripts/convert_recording.py converts its recording')
    if version < VERSION:
        raise VersionError(f'the chunk is version {version}: scripts/convert_recording.py converts its recording to {VERSION}')
    if version > VERSION:
        raise VersionError(f'the chunk is version {version}, this reader knows {VERSION}')


@dataclass(frozen=True)
class ChunkInfo:
    """What stays the same through a chunk: its frame rate and its picture tracks' headers, in the order of its
    streams; the first line of its captures."""
    fps: float
    pictures: tuple[TrackHeader, ...]


def info_line(info: ChunkInfo) -> str:
    return json.dumps({'version': VERSION, 'fps': info.fps, 'tracks': [header.to_json() for header in info.pictures]},
                      allow_nan=False) + '\n'


def chunk_info(values: dict) -> ChunkInfo:
    """The captures' info line as a `ChunkInfo`. Raises a `RefusedError`, and KeyError or ValueError for a line that
    is none."""
    _check_version(values)
    return ChunkInfo(float(values['fps']), tuple(TrackHeader.from_json(header) for header in values['tracks']))


def header_line(header: TrackHeader) -> str:
    return json.dumps({'version': VERSION, **header.to_json()}, allow_nan=False) + '\n'


def capture_line(number: int, timestamp: float, latencies: dict[str, float | None]) -> str:
    """A capture's line: its frame number, its capture time and the latency of each picture track that came, null
    where none was recorded."""
    return json.dumps({'frame': number, 'timestamp': timestamp, 'latency': latencies}, allow_nan=False) + '\n'


def sample_line(sample: LineSample) -> str:
    """A sample's line, JSON: a value with a missing number (NaN) is refused, as a producer writes it null."""
    return json.dumps({'timestamp': sample.timestamp, 'latency': sample.latency, 'value': sample.value}, allow_nan=False) + '\n'


def tag_values(info: ChunkInfo, lines: Sequence[TrackHeader]) -> dict[str, str]:
    """The chunk's tags: the layout's version, its fps and every track's header, its pictures' and its lines'."""
    return {'version': str(VERSION), 'fps': str(info.fps),
            'tracks': json.dumps([header.to_json() for header in (*info.pictures, *lines)], allow_nan=False)}


def tags_headers(tags: dict[str, str]) -> list[TrackHeader] | None:
    """Every track's header from a chunk's tags, as `merge_chunk` writes them, by their names in lower case; None for a
    chunk whose tags lack them. Raises a `RefusedError`."""
    if 'version' not in tags and 'tracks' not in tags:
        return None
    try:
        _check_version({'version': int(tags['version'])} if 'version' in tags else {})
        return [TrackHeader.from_json(header) for header in json.loads(tags['tracks'])]
    except (ValueError, TypeError, KeyError) as e:
        logger.warning('Chunk tags without its headers: %s', e)
        return None


class _Lines[T](Sequence[T]):
    """A file's lines after its first, each parsed when it is first read and kept. A last line that does not parse is
    left out: a chunk cut off by a crash stops there, and what came before it is good."""

    def __init__(self, lines: list[str], name: str) -> None:
        self._lines: list[str] = lines
        while self._lines:
            try:
                self._parse(json.loads(self._lines[-1]))
                break
            except (ValueError, TypeError, KeyError) as e:
                logger.warning('%s cut short: %s', name, e)
                self._lines.pop()
        self._parsed: list[T | None] = [None] * len(self._lines)

    def _parse(self, values: dict) -> T:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self._lines)

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> list[T]: ...

    def __getitem__(self, index: int | slice) -> T | list[T]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        parsed: T | None = self._parsed[index]
        if parsed is None:
            parsed = self._parse(json.loads(self._lines[index]))
            self._parsed[index] = parsed
        return parsed


@dataclass(frozen=True)
class CaptureLine:
    """One capture of a chunk: its frame number in the pictures, its capture time and the latency of each picture
    track that came, by name (absent: it never came; None: none was recorded)."""
    frame: int
    timestamp: float
    latencies: dict[str, float | None]


class CaptureLines(_Lines[CaptureLine]):
    def _parse(self, values: dict) -> CaptureLine:
        latencies: dict[str, Any] = values['latency']
        return CaptureLine(int(values['frame']), float(values['timestamp']),
                           {str(name): float(latency) if latency is not None else None for name, latency in latencies.items()})


class SampleLines(_Lines[LineSample]):
    def _parse(self, values: dict) -> LineSample:
        latency: float | None = values.get('latency')
        return LineSample(float(values['timestamp']), latency, values.get('value'))


@dataclass(frozen=True)
class Captures:
    """A chunk's captures: its info, None for a chunk whose first line a crash cut off, and one line per capture, by
    frame number."""
    info: ChunkInfo | None
    lines: Sequence[CaptureLine]


@dataclass(frozen=True)
class LineTrack:
    """A chunk's line track: its header, and its samples in the order of their captures."""
    header: TrackHeader
    samples: Sequence[LineSample]

    def at(self, timestamp: float) -> LineSample | None:
        """The sample of the capture at `timestamp`; None where none came."""
        index: int = bisect_left(self.samples, timestamp, key=lambda sample: sample.timestamp)
        if index < len(self.samples) and self.samples[index].timestamp == timestamp:
            return self.samples[index]
        return None


def parse_captures(text: str) -> Captures:
    """The info line and one `CaptureLine` per following line. Raises a `RefusedError`."""
    lines: list[str] = text.splitlines()
    try:
        info: ChunkInfo | None = chunk_info(json.loads(lines[0])) if lines else None
    except (ValueError, TypeError, KeyError) as e:
        logger.warning('Chunk captures without their info line: %s', e)
        return Captures(None, [])
    return Captures(info, CaptureLines(lines[1:], 'Chunk captures'))


def parse_line_track(text: str) -> LineTrack | None:
    """The header and the samples of a line track's file; None for one without its header. Raises a `RefusedError`."""
    lines: list[str] = text.splitlines()
    if not lines:
        logger.warning('A line track without its header: the file is empty')
        return None
    try:
        values: dict = json.loads(lines[0])
        _check_version(values)
        header: TrackHeader = TrackHeader.from_json(values)
    except (ValueError, TypeError, KeyError) as e:
        logger.warning('A line track without its header: %s', e)
        return None
    return LineTrack(header, SampleLines(lines[1:], f'Line track {header.name}'))


def number(value: float) -> float | None:
    """A number for a line, None for one that is missing."""
    return value if math.isfinite(value) else None


def read_number(value: float | None) -> float:
    """A line's number, NaN for null."""
    return value if value is not None else math.nan


def line_text(path: Path, track: str) -> str | None:
    """A chunk's line track as its lines: attached to its `.mkv`, or beside its `.mp4` clip; None when it has none.
    Raises OSError for a file that cannot be read."""
    if path.suffix != Container.MKV.value:
        beside: Path = line_beside(path, track)
        return beside.read_text(encoding='utf-8') if beside.is_file() else None
    data: bytes | None = read_attachment(path, attachment_name(track))
    return data.decode('utf-8').replace('\r\n', '\n') if data is not None else None


def read_captures(path: Path) -> Captures:
    """A chunk's captures; empty for a clip without them. Raises a `RefusedError`, and OSError for a file that cannot
    be read."""
    text: str | None = line_text(path, CAPTURES)
    return parse_captures(text) if text is not None else Captures(None, [])


def read_line_track(path: Path, track: str) -> LineTrack | None:
    """A chunk's line track; None where it has none. Raises a `RefusedError`, and OSError for a file that cannot be
    read."""
    text: str | None = line_text(path, track)
    return parse_line_track(text) if text is not None else None


def line_beside(clip: Path, track: str) -> Path:
    """A line track's file beside an `.mp4` chunk's clip: `0_poses_001.jsonl` beside `0_color_001.mp4`."""
    name: tuple[int, int] | None = parse_name(clip.stem)
    if name is None:
        raise ValueError(f'Not a chunk file: {clip.name}')
    return clip.with_name(make_track_name(name[0], track, name[1], LINE_SUFFIX))


def line_headers(paths: Sequence[Path]) -> list[TrackHeader]:
    """The headers of line track files, each its first line; one without is left out."""
    headers: list[TrackHeader] = []
    for path in paths:
        try:
            with path.open(encoding='utf-8') as file:
                values: dict = json.loads(file.readline())
            if values.get('version') == VERSION:
                headers.append(TrackHeader.from_json(values))
        except (OSError, ValueError, TypeError, KeyError) as e:
            logger.warning('No header in %s: %s', path.name, e)
    return headers


def _run(args: list[str]) -> bool:
    process: subprocess.Popen = popen(args, subprocess.DEVNULL, subprocess.DEVNULL, background=True)
    _, errors = process.communicate()
    if process.returncode != 0:
        logger.error('ffmpeg failed: %s', errors.decode(errors='replace').strip())
        return False
    return True


def merge_args(pictures: Sequence[str], lines: Sequence[tuple[str, Path]], info: ChunkInfo | None,
               headers: Sequence[TrackHeader]) -> list[str]:
    """ffmpeg's arguments that title each picture stream by its track, attach each line track's file under its
    track's name, and put the headers into the tags."""
    args: list[str] = []
    for i, name in enumerate(pictures):
        args += [f'-metadata:s:v:{i}', f'title={name}']
    for i, (name, path) in enumerate(lines):
        args += ['-attach', str(path), f'-metadata:s:t:{i}', f'mimetype={LINE_MIMETYPE}',
                 f'-metadata:s:t:{i}', f'filename={attachment_name(name)}']
    if info is not None:
        for key, value in tag_values(info, headers).items():
            args += ['-metadata', f'{key}={value}']
    return args


def merge_chunk(pictures: Sequence[tuple[str, Path]], lines: Sequence[tuple[str, Path]], output: Path) -> bool:
    """The picture tracks by stream copy into the `.mkv` at `output`, in their order, each titled by its track's name,
    and the line tracks attached (`captures` among them), their headers in the tags. The parts are removed only when
    the file is there; False leaves them."""
    captures: Path | None = next((path for name, path in lines if name == CAPTURES), None)
    info: ChunkInfo | None = parse_captures(captures.read_text(encoding='utf-8')).info if captures is not None else None
    headers: list[TrackHeader] = line_headers([path for name, path in lines if name != CAPTURES])
    inputs: list[str] = [arg for _, path in pictures for arg in ('-i', str(path))]
    maps: list[str] = [arg for i in range(len(pictures)) for arg in ('-map', f'{i}:v:0')]
    done: bool = _run(['-y', *inputs, *maps, '-c', 'copy', *merge_args([name for name, _ in pictures], lines, info, headers),
                       str(output)])
    if done:
        for _, part in (*pictures, *lines):
            part.unlink(missing_ok=True)
    return done


def keep_chunk(clip: Path, lines: Sequence[Path], output_folder: Path) -> bool:
    """`clip` and its line tracks' files moved as they are into `output_folder`: an `.mp4` chunk; False when a move
    failed."""
    try:
        for part in (clip, *lines):
            shutil.move(part, output_folder / part.name)
    except OSError as e:
        logger.error('Chunk %s not kept: %s', clip.name, e)
        return False
    return True


def finish_unmerged(folders: list[Path], output_path: Path, container: Container = Container.MKV) -> None:
    """Finish what a crash left in the temp `folders` as `container`: a chunk whose captures and every picture track
    their info names are there. A picture track cut off mid-write has no playable file, so its merge fails and its parts
    stay."""
    for folder in folders:
        for captures in folder.glob(f'*_{CAPTURES}_*{LINE_SUFFIX}'):
            try:
                _finish_unmerged_chunk(folder, captures, output_path, container)
            except Exception:
                logger.exception('Chunk %s of %s not finished', captures.name, folder.name)
        try:
            if not any(folder.iterdir()):
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            logger.exception('Temp folder %s not removed', folder)


def _finish_unmerged_chunk(folder: Path, captures: Path, output_path: Path, container: Container) -> None:
    """One chunk a crash left in `folder`, by its captures, once all its picture tracks are there."""
    name: tuple[int, int] | None = parse_name(captures.stem)
    if name is None:
        return
    cam, chunk = name
    info: ChunkInfo | None = parse_captures(captures.read_text(encoding='utf-8')).info
    if info is None:
        return
    suffix: str = container.value if container == Container.MP4 else PICTURE_SUFFIX
    pictures: list[tuple[str, Path]] = [(header.name, folder / make_track_name(cam, header.name, chunk, suffix))
                                        for header in info.pictures]
    if not pictures or not all(path.is_file() for _, path in pictures):
        return
    lines: list[tuple[str, Path]] = [(track_of(path.stem) or '', path) for path in sorted(folder.glob(f'{cam}_*_{chunk:03d}{LINE_SUFFIX}'))]
    target: Path = output_path / folder.name
    target.mkdir(parents=True, exist_ok=True)
    logger.info('Finishing chunk %s of %s', captures.name, folder.name)
    if container == Container.MP4:
        keep_chunk(pictures[0][1], [path for _, path in lines], target)
    else:
        merge_chunk(pictures, lines, target / make_chunk_name(cam, chunk))


def picture_headers(headers: Sequence[TrackHeader]) -> list[TrackHeader]:
    return [header for header in headers if header.kind == TrackKind.PICTURE]


def line_track_headers(headers: Sequence[TrackHeader]) -> list[TrackHeader]:
    return [header for header in headers if header.kind == TrackKind.LINE]


def held_headers(captures: Captures, lines: dict[str, LineTrack]) -> dict[str, TrackHeader]:
    """The headers a chunk holds, by name: its pictures', from its captures' info, and its line tracks'."""
    held: dict[str, TrackHeader] = {header.name: header for header in captures.info.pictures} if captures.info is not None else {}
    return held | {name: track.header for name, track in lines.items()}


def jsonable(value: Any) -> Any:
    """A value as JSON holds it: a tuple as a list."""
    return json.loads(json.dumps(value))
