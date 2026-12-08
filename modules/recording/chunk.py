"""One recorded chunk of a camera: a file per track, `<cam>_<track>_<chunk>`, a picture track an `.mp4` and a line
track a `.csv`, the captures in `<cam>_captures_<chunk>.csv` and the tracks' headers in `<cam>_headers_<chunk>.json`.

A picture track is written fragmented in the temp folder, so a crash leaves it readable, and copied when the chunk
ends (`finish_chunk`) into a plain `.mp4` with its index and frame count; the rows move as they are.

A line track's file has one row per sample, and per player or track where a sample holds several: its frame, its
capture time and the producer's columns (`TrackHeader.columns`); a sample with nobody in it has no row. The captures
have one row per capture: its frame number in the pictures, its capture time, and per track whether it came (or for a
line track, ran) and its latency (empty: none recorded). An empty cell is a value not there, NaN for a number. The
headers hold the layout's version, the fps, every track's header and, optionally, facts about the whole recording
(`info`), written with the chunk's first capture.

`VERSION` is the layout's number. A clip without headers is version 1 and holds only its color; a chunk of another
version is refused, and a folder of the layout before (`.mkv` chunks, `.jsonl` lines) is converted by
`scripts/convert_recording.py`."""

import csv
import io
import json
import logging
import math
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, overload

from modules.video import run

from .track import LineSample, Row, TrackHeader, TrackKind

logger = logging.getLogger(__name__)

VERSION: int = 2                    # the layout written; a field added keeps it, a field whose meaning changes raises it

PICTURE_SUFFIX: str = '.mp4'
LINE_SUFFIX: str = '.csv'
HEADERS_SUFFIX: str = '.json'
CAPTURES: str = 'captures'          # the recorder's own rows
HEADERS: str = 'headers'            # the chunk's headers
RESERVED: tuple[str, ...] = (CAPTURES, HEADERS)
FRAME: str = 'frame'                # the columns every line track's file starts with
TIMESTAMP: str = 'timestamp'
LATENCY: str = '_latency'           # after a track's name: its latency's column in the captures
OLD_SUFFIXES: tuple[str, ...] = ('.mkv', '.jsonl')     # the files of the layout before
FINISH_TIMEOUT: float = 600.0       # s a picture track's copy may take


def make_track_name(cam_id: int, track: str, chunk: int, suffix: str) -> str:
    """A track's file of a chunk."""
    return f"{cam_id}_{track}_{chunk:03d}{suffix}"


def parse_name(stem: str) -> tuple[int, int] | None:
    """The camera and the chunk number of a chunk's file name, `<cam>_<track>_<chunk>`; None for another name."""
    parts: list[str] = stem.split('_')
    if len(parts) < 3 or not (parts[0].isdigit() and parts[-1].isdigit()) or not all(parts[1:-1]):
        return None
    return int(parts[0]), int(parts[-1])


def track_of(stem: str) -> str | None:
    """The track of a `<cam>_<track>_<chunk>` file name; None for another."""
    return '_'.join(stem.split('_')[1:-1]) if parse_name(stem) is not None else None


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


@dataclass(frozen=True)
class ChunkFiles:
    """A camera's chunk in a folder: where each of its files is."""
    folder: Path
    cam_id: int
    chunk: int

    def picture(self, track: str) -> Path:
        return self.folder / make_track_name(self.cam_id, track, self.chunk, PICTURE_SUFFIX)

    def line(self, track: str) -> Path:
        return self.folder / make_track_name(self.cam_id, track, self.chunk, LINE_SUFFIX)

    @property
    def captures(self) -> Path:
        return self.line(CAPTURES)

    @property
    def headers(self) -> Path:
        return self.folder / make_track_name(self.cam_id, HEADERS, self.chunk, HEADERS_SUFFIX)

    def clip(self) -> Path | None:
        """A version 1 chunk's clip, its one `.mp4`; None where it has none."""
        return next(iter(sorted(self.folder.glob(f'{self.cam_id}_*_{self.chunk:03d}{PICTURE_SUFFIX}'))), None)


class RefusedError(Exception):
    """A chunk that does not play: nothing of it is read."""


class VersionError(RefusedError):
    """A chunk of another version than this reader's, or with headers and no version."""


def _check_version(values: dict) -> None:
    """Refuses headers of another version than this reader's."""
    version: int | None = values.get('version')
    if version is None:
        raise VersionError('the chunk has headers and no version')
    if version != VERSION:
        raise VersionError(f'the chunk is version {version}, this reader knows {VERSION}')


@dataclass(frozen=True)
class ChunkInfo:
    """What stays the same through a chunk: its frame rate, every track's header, the producers' order, and facts about
    the whole recording, by name, JSON (empty: none)."""
    fps: float
    headers: tuple[TrackHeader, ...]
    info: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def pictures(self) -> tuple[TrackHeader, ...]:
        return tuple(header for header in self.headers if header.kind == TrackKind.PICTURE)

    @property
    def lines(self) -> tuple[TrackHeader, ...]:
        return tuple(header for header in self.headers if header.kind == TrackKind.LINE)


def headers_text(info: ChunkInfo) -> str:
    values: dict[str, Any] = {'version': VERSION, 'fps': info.fps}
    if info.info:
        values['info'] = info.info
    return json.dumps(values | {'tracks': [header.to_json() for header in info.headers]}, allow_nan=False, indent=2) + '\n'


def parse_headers(text: str) -> ChunkInfo:
    """A chunk's headers. Raises a `RefusedError`, and KeyError or ValueError for a text that is none."""
    values: dict = json.loads(text)
    _check_version(values)
    return ChunkInfo(float(values['fps']), tuple(TrackHeader.from_json(header) for header in values['tracks']),
                     dict(values.get('info') or {}))


def read_info(files: ChunkFiles) -> ChunkInfo | None:
    """A chunk's headers; None for a clip without them (version 1). Raises a `RefusedError`, also for headers that do
    not read, and OSError for a file that cannot be read."""
    if not files.headers.is_file():
        return None
    try:
        return parse_headers(files.headers.read_text(encoding='utf-8'))
    except (ValueError, TypeError, KeyError) as e:
        raise RefusedError(f'{files.headers.name} does not read: {e}') from e


# CELLS: a value as the CSV holds it, and back

def cell(value: Any) -> str:
    """A value as a cell: empty for None and NaN, 1 or 0 for a truth, a number as Python writes it back exactly."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return ''
    if isinstance(value, bool):
        return '1' if value else '0'
    return str(value)


def read_float(value: Any) -> float:
    """A cell's number, NaN where it is empty."""
    return float(value) if value not in ('', None) else math.nan


def read_int(value: Any) -> int:
    return int(value)


def read_optional_int(value: Any) -> int | None:
    """A cell's whole number, None where it is empty."""
    return int(value) if value not in ('', None) else None


def read_bool(value: Any) -> bool:
    return value in ('1', 1, True)


def csv_line(cells: Sequence[Any]) -> str:
    """One row of a CSV file, its cells as `cell` writes them, quoted only where a cell needs it."""
    out: io.StringIO = io.StringIO()
    csv.writer(out, lineterminator='\n').writerow([cell(value) for value in cells])
    return out.getvalue()


def capture_columns(info: ChunkInfo) -> list[str]:
    """The captures' columns: the frame, its capture time, and per track whether it came and its latency."""
    return [FRAME, TIMESTAMP, *(column for header in info.headers for column in (header.name, header.name + LATENCY))]


def line_columns(header: TrackHeader) -> list[str]:
    """A line track's columns: the frame, its capture time and the producer's."""
    return [FRAME, TIMESTAMP, *header.columns]


def capture_line(info: ChunkInfo, frame: int, timestamp: float, latencies: dict[str, float | None]) -> str:
    """A capture's row: its frame number, its capture time, and per track whether it came, by `latencies`, which holds
    the latency of each that came (None: none recorded)."""
    cells: list[Any] = [frame, timestamp]
    for header in info.headers:
        came: bool = header.name in latencies
        cells += [came, latencies[header.name] if came else None]
    return csv_line(cells)


def row_lines(header: TrackHeader, frame: int, timestamp: float, rows: Sequence[Row]) -> str:
    """A sample's rows in a line track's file."""
    return ''.join(csv_line([frame, timestamp, *(row.get(column) for column in header.columns)]) for row in rows)


class _Rows[T](Sequence[T]):
    """A CSV file's rows after its header, each parsed when it is first read and kept. A last row cut short is left
    out: a chunk cut off by a crash stops there, and what came before it is good."""

    def __init__(self, lines: list[str], columns: list[str], name: str) -> None:
        self._columns: list[str] = columns
        self._lines: list[str] = lines
        while self._lines:
            try:
                self._parse(self._fields(self._lines[-1]))
                break
            except (ValueError, TypeError, KeyError) as e:
                logger.warning('%s cut short: %s', name, e)
                self._lines.pop()
        self._parsed: list[T | None] = [None] * len(self._lines)

    def _fields(self, line: str) -> dict[str, str]:
        fields: list[str] = next(csv.reader([line]))
        if len(fields) != len(self._columns):
            raise ValueError(f'{len(fields)} cells, not {len(self._columns)}')
        return dict(zip(self._columns, fields))

    def _parse(self, fields: dict[str, str]) -> T:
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
            parsed = self._parse(self._fields(self._lines[index]))
            self._parsed[index] = parsed
        return parsed


@dataclass(frozen=True)
class CaptureLine:
    """One capture of a chunk: its frame number in the pictures, its capture time and the latency of each track that
    came, by name (absent: it never came; None: none was recorded)."""
    frame: int
    timestamp: float
    latencies: dict[str, float | None]


class CaptureLines(_Rows[CaptureLine]):
    def __init__(self, lines: list[str], columns: list[str], tracks: Sequence[str]) -> None:
        self._tracks: tuple[str, ...] = tuple(tracks)
        super().__init__(lines, columns, 'Chunk captures')

    def _parse(self, fields: dict[str, str]) -> CaptureLine:
        latencies: dict[str, float | None] = {}
        for track in self._tracks:
            if read_bool(fields[track]):
                latency: str = fields[track + LATENCY]
                latencies[track] = float(latency) if latency else None
        return CaptureLine(int(fields[FRAME]), float(fields[TIMESTAMP]), latencies)


@dataclass(frozen=True)
class Captures:
    """A chunk's captures: its info, None for a clip without it, and one row per capture, by frame number."""
    info: ChunkInfo | None
    lines: Sequence[CaptureLine]


def _header_row(text: str) -> tuple[list[str], list[str]]:
    """A CSV file's columns and its lines after them."""
    lines: list[str] = text.splitlines()
    if not lines:
        return [], []
    return next(csv.reader([lines[0]])), lines[1:]


def parse_captures(info: ChunkInfo, text: str) -> Captures:
    """The captures' rows of a chunk of `info`."""
    columns, lines = _header_row(text)
    if columns != capture_columns(info):
        logger.warning('Chunk captures with other columns than its headers name: %s', ', '.join(columns))
        return Captures(info, [])
    return Captures(info, CaptureLines(lines, columns, [header.name for header in info.headers]))


def read_captures(files: ChunkFiles) -> Captures:
    """A chunk's captures; empty for a clip without them. Raises a `RefusedError`, and OSError for a file that cannot
    be read."""
    info: ChunkInfo | None = read_info(files)
    if info is None:
        return Captures(None, [])
    if not files.captures.is_file():
        return Captures(info, [])
    return parse_captures(info, files.captures.read_text(encoding='utf-8'))


class LineTrack:
    """A chunk's line track: its header, and its rows by frame, parsed when a frame's sample is first read."""

    def __init__(self, header: TrackHeader, text: str) -> None:
        self.header: TrackHeader = header
        columns, lines = _header_row(text)
        self._columns: list[str] = columns
        self._lines: dict[int, list[str]] = {}
        if columns[:2] != [FRAME, TIMESTAMP]:
            logger.warning('Line track %s without its columns', header.name)
            return
        for line in lines:
            frame: str = line.split(',', 1)[0]
            if frame.isdigit():
                self._lines.setdefault(int(frame), []).append(line)

    def rows(self, frame: int) -> list[Row]:
        """A frame's rows, their cells as text, by column; a row cut short is left out."""
        return [dict(zip(self._columns, fields)) for fields in csv.reader(self._lines.get(frame, ()))
                if len(fields) == len(self._columns)]

    def sample(self, line: CaptureLine) -> LineSample | None:
        """The sample of a capture: its rows; None where the track did not run."""
        if self.header.name not in line.latencies:
            return None
        return LineSample(line.timestamp, line.latencies[self.header.name], self.rows(line.frame))


def read_line_track(files: ChunkFiles, header: TrackHeader) -> LineTrack | None:
    """A chunk's line track of `header`, the chunk's own; None where its file is missing. Raises OSError for a file
    that cannot be read."""
    path: Path = files.line(header.name)
    return LineTrack(header, path.read_text(encoding='utf-8')) if path.is_file() else None


def read_line_samples(files: ChunkFiles, track: str) -> list[LineSample] | None:
    """A chunk's samples of the line track `track`, one per capture it ran on; None where the chunk holds no such
    track."""
    captures: Captures = read_captures(files)
    header: TrackHeader | None = held_headers(captures.info).get(track)
    lines: LineTrack | None = read_line_track(files, header) if header is not None and header.kind == TrackKind.LINE else None
    if lines is None:
        return None
    return [sample for line in captures.lines if (sample := lines.sample(line)) is not None]


# WRITING: a chunk's files while it is recorded, and the chunk finished

class ChunkWriter:
    """A camera's chunk's rows as the recorder writes them, in the temp folder: the captures' and each line track's
    files, each with its columns, opened with the chunk; the headers, with the recording's `info`, with its first
    capture."""

    def __init__(self, files: ChunkFiles, fps: float, headers: Sequence[TrackHeader], info: dict[str, Any] | None = None) -> None:
        self.files: ChunkFiles = files
        self.fps: float = fps
        self.headers: tuple[TrackHeader, ...] = tuple(headers)
        self.recording_info: dict[str, Any] = dict(info or {})
        self.lines: tuple[TrackHeader, ...] = tuple(header for header in headers if header.kind == TrackKind.LINE)
        self.info: ChunkInfo | None = None          # with the first capture
        self.count: int = 0                         # the captures written
        self._files: dict[str, TextIO] = {CAPTURES: files.captures.open('w', encoding='utf-8', newline='')}
        self._files[CAPTURES].write(csv_line(capture_columns(ChunkInfo(fps, self.headers))))
        for header in self.lines:
            self._files[header.name] = files.line(header.name).open('w', encoding='utf-8', newline='')
            self._files[header.name].write(csv_line(line_columns(header)))

    def write(self, timestamp: float, rows: dict[str, list[Row]], latencies: dict[str, float | None],
              infos: dict[str, dict[str, Any]]) -> None:
        """A capture: the rows of each line track that ran, and its row with the latency of each track that came;
        the first writes the headers, the picture tracks' with `infos`."""
        if self.info is None:
            self.info = ChunkInfo(self.fps, tuple(header.with_info(infos.get(header.name, header.info)) for header in self.headers),
                                  self.recording_info)
            self.files.headers.write_text(headers_text(self.info), encoding='utf-8')
        for header in self.lines:
            if header.name in rows:
                self._files[header.name].write(row_lines(header, self.count, timestamp, rows[header.name]))
        self._files[CAPTURES].write(capture_line(self.info, self.count, timestamp, latencies))
        self.count += 1

    def close(self) -> None:
        for file in self._files.values():
            file.close()
        self._files.clear()


def _copy_picture(part: Path, output: Path) -> bool:
    """A fragmented picture track copied, stream by stream, into a plain `.mp4`; False where ffmpeg failed."""
    try:
        run(['-y', '-i', str(part), '-map', '0:v:0', '-c', 'copy', str(output)], timeout=FINISH_TIMEOUT)
    except (RuntimeError, OSError) as e:
        logger.error('%s not copied: %s', part.name, e)
        return False
    return True


def finish_chunk(files: ChunkFiles, output_folder: Path) -> bool:
    """A chunk's files from the temp folder into `output_folder`: each picture track its headers name copied into a
    plain `.mp4`, the rows and the headers moved. The parts are removed only when all are there; False leaves them. A
    chunk without headers got no capture, and its parts are removed."""
    info: ChunkInfo | None = read_info(files)
    parts: list[Path] = [path for path in files.folder.glob(f'{files.cam_id}_*_{files.chunk:03d}.*')
                         if parse_name(path.stem) == (files.cam_id, files.chunk)]
    if info is None:
        for part in parts:
            part.unlink(missing_ok=True)
        return True
    output: ChunkFiles = ChunkFiles(output_folder, files.cam_id, files.chunk)
    done: bool = all(_copy_picture(files.picture(header.name), output.picture(header.name)) for header in info.pictures
                     if files.picture(header.name).is_file())
    if not done:
        return False
    try:
        for part in parts:
            if part.suffix != PICTURE_SUFFIX:
                shutil.move(part, output_folder / part.name)
    except OSError as e:
        logger.error('Chunk %d of camera %d not finished: %s', files.chunk, files.cam_id, e)
        return False
    for part in parts:
        part.unlink(missing_ok=True)
    return True


def finish_unfinished(folders: list[Path], output_path: Path) -> None:
    """Finish what a crash left in the temp `folders`: each chunk with headers, its picture tracks up to the last
    fragment written."""
    for folder in folders:
        for headers in folder.glob(f'*_{HEADERS}_*{HEADERS_SUFFIX}'):
            name: tuple[int, int] | None = parse_name(headers.stem)
            if name is None:
                continue
            target: Path = output_path / folder.name
            try:
                target.mkdir(parents=True, exist_ok=True)
                logger.info('Finishing chunk %s of %s', headers.name, folder.name)
                finish_chunk(ChunkFiles(folder, *name), target)
            except Exception:
                logger.exception('Chunk %s of %s not finished', headers.name, folder.name)
        try:
            if not any(folder.iterdir()):
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            logger.exception('Temp folder %s not removed', folder)


def older_layout(folder: Path) -> bool:
    """A folder of the layout before: `.mkv` chunks or `.jsonl` lines, which `scripts/convert_recording.py` converts."""
    return any(path.suffix in OLD_SUFFIXES for path in folder.iterdir() if path.is_file())


def held_headers(info: ChunkInfo | None) -> dict[str, TrackHeader]:
    """The headers a chunk holds, by name: every track its info names; none for a clip without it."""
    return {header.name: header for header in info.headers} if info is not None else {}


def picture_headers(headers: Sequence[TrackHeader]) -> list[TrackHeader]:
    return [header for header in headers if header.kind == TrackKind.PICTURE]


def line_track_headers(headers: Sequence[TrackHeader]) -> list[TrackHeader]:
    return [header for header in headers if header.kind == TrackKind.LINE]
