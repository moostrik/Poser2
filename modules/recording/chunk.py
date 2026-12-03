"""One recorded chunk: color, depth and its confidence when recorded, and what the camera reported, as one `.mkv`
or as the color `.mp4` with the metadata `.jsonl` beside it (`Container`).

The tracks are recorded apart, in the temp folder, and for a `.mkv` merged by stream copy when the chunk ends.
The fixed info of the chunk goes into the file's tags; the per-frame lines go in as an attachment. The image tracks
are `Track`'s, each its stream in the `.mkv`: 0 color, 1 depth, 2 the depth's confidence.

The frames are as the camera delivered them: `straightened` says whether they were straight then, straightened and
mirrored, and `mirror` that they are still to be mirrored, as `CameraFrame`'s do; a chunk with both is refused. A replay straightens one not straightened
again from its readings and the app's rotation. The tracklets and the poses are in the straight image, the one the
models see: straightened and mirrored.
One line per frame, in the frames' order, so a line's place is its frame's number.

`VERSION` is the layout's number, in the info line and the tags. A clip without metadata is version 1 and holds no
number; metadata without one is of a layout before the numbers, and refused (`scripts/convert_recording.py` converts
it). A field of a line the reader does not know is skipped, and named once in the log.
"""

import json
import logging
import math
import shutil
import subprocess
import time
from dataclasses import MISSING, asdict, dataclass, fields
from enum import Enum, IntEnum
from pathlib import Path
from collections.abc import Sequence
from typing import TypeAlias, overload

import numpy as np

from modules.camera import CameraTracklet, DepthAlignment, FrameReadings, SourceFrame, Tracklet, TrackletDict, TrackingStatus
from modules.utils import Rect
from modules.video import popen, read_attachment

logger = logging.getLogger(__name__)

VERSION: int = 2        # the layout written; a field added keeps it, a field whose meaning changes raises it

METADATA_MIMETYPE: str = 'application/x-ndjson'
METADATA_SUFFIX: str = '.jsonl'
METADATA_LABEL: str = 'M'
DEPTH_SUFFIX: str = '.mkv'      # the depth's and the confidence's file while the chunk is recorded


class Track(IntEnum):
    """The tracks of a chunk: its image tracks, each its stream index in the `.mkv` (the color, the depth, and the
    depth's confidence), and its timed metadata tracks in the per-frame lines (the tracklets, the poses, and the players
    a camera that picks its players holds, as it hands them on)."""
    VIDEO = 0
    DEPTH = 1
    CONFIDENCE = 2
    TRACKLETS = 3
    POSES = 4
    PLAYERS = 5


IMAGE_TRACKS: tuple[Track, ...] = (Track.VIDEO, Track.DEPTH, Track.CONFIDENCE)     # in the `.mkv`'s order

TRACK_LABELS: dict[Track, str] = {     # an image track's letter in its file's name while the chunk is recorded
    Track.VIDEO: 'C',
    Track.DEPTH: 'D',
    Track.CONFIDENCE: 'F',
}


def image_tracks(tracks: Sequence[Track]) -> list[Track]:
    """The image tracks of `tracks`, in the `.mkv`'s order; the confidence only with its depth, which it rides on."""
    return [track for track in IMAGE_TRACKS if track in tracks and (track != Track.CONFIDENCE or Track.DEPTH in tracks)]


class Container(Enum):
    """The file a chunk ends as: one `.mkv` of its tracks with the metadata attached, or its color track as an
    `.mp4` any player plays, with the metadata beside it and no depth."""
    MKV = '.mkv'
    MP4 = '.mp4'


def make_file_name(cam_id: int, track: Track, chunk: int, suffix: str) -> str:
    """An image track's file while the chunk is recorded, and a color-only clip of before."""
    return f"{cam_id}_{TRACK_LABELS[track]}_{chunk:03d}{suffix}"


def make_chunk_name(cam_id: int, chunk: int) -> str:
    """The one file a chunk ends as."""
    return f"{cam_id}_{chunk:03d}.mkv"


def make_metadata_name(cam_id: int, chunk: int) -> str:
    """A chunk's metadata file: while it is recorded, and beside an `.mp4` chunk's color clip."""
    return f"{cam_id}_{METADATA_LABEL}_{chunk:03d}{METADATA_SUFFIX}"


def parse_name(stem: str) -> tuple[int, int] | None:
    """The camera and the chunk number of a chunk's file name, `<cam>_<chunk>` or `<cam>_<label>_<chunk>`; None for
    another name."""
    parts: list[str] = stem.split('_')
    if len(parts) not in (2, 3) or not (parts[0].isdigit() and parts[-1].isdigit()):
        return None
    return int(parts[0]), int(parts[-1])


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
class ChunkInfo:
    """What stays the same through a chunk: the first line of its metadata, and its tags.
    `depth_alignment` is the depth's, as the camera gave it; None for depth recorded on the video's
    view already. `depth` says the chunk holds a depth track, `confidence` that it holds the depth's
    confidence too; `tracklets`, `poses` and `players` that it holds those tracks, set at its start from what the
    recorder takes, however many came (`chunk_tracks`). `straightened` says whether the video was straightened when
    delivered, its first frame's (`CameraFrame.straightened`); the tracklets and poses are in the straight image either way. `depth_step_mm` is the unit of the depth track's
    values; a chunk without it was recorded in 3 mm."""
    width: int
    height: int
    intrinsics: list[list[float]] | None
    mirror: bool
    fps: float
    depth_alignment: DepthAlignment | None = None
    depth: bool = True
    confidence: bool = False
    tracklets: bool = False
    poses: bool = False
    straightened: bool = False
    depth_step_mm: int = 3
    players: bool = False


def chunk_tracks(info: ChunkInfo | None) -> set[Track]:
    """The tracks a chunk holds by its info: the color always, the rest as the info says. A chunk without info, whose
    metadata a crash cut off, holds color and depth."""
    if info is None:
        return {Track.VIDEO, Track.DEPTH}
    held: dict[Track, bool] = {Track.VIDEO: True, Track.DEPTH: info.depth, Track.CONFIDENCE: info.depth and info.confidence,
                               Track.TRACKLETS: info.tracklets, Track.POSES: info.poses, Track.PLAYERS: info.players}
    return {track for track, holds in held.items() if holds}


# A frame's poses by track_id: the box they were found in (x, y, width, height, float32 (4,)) and the
# points in it (float32 (17, 3): x, y, score).
PoseArrays: TypeAlias = dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class FrameMetadata:
    """What a chunk keeps of one frame beside its images: its capture time, the camera's readings,
    the frame's latency (its arrival minus its capture, s), the camera's tracklets of it as the
    camera gave them and their latency, the host's poses of it and their latency, and the recorded frame
    it is where the camera was fed a recording, and the players a camera that picks its players held, by slot, as they
    came with its tracklets. None is a value not there: `tracklets` None is a frame no tracklets came for, `poses` None a
    frame nobody asked poses for, `players` None a frame no tracklets came for or a camera that picks nobody; an empty
    one is a frame with no player held. A missing number is NaN."""
    timestamp: float
    readings: FrameReadings | None = None
    video_latency: float | None = None
    tracklets: list[CameraTracklet] | None = None
    tracklet_latency: float | None = None
    poses: PoseArrays | None = None
    pose_latency: float | None = None
    source_frame: SourceFrame | None = None
    players: TrackletDict[None] | None = None


@dataclass(frozen=True)
class ChunkMetadata:
    info: ChunkInfo | None
    frames: Sequence[FrameMetadata]     # by frame number


_unknown: set[str] = set()      # the fields skipped and named in the log


def _known(values: dict, names: frozenset[str], part: str) -> dict:
    """The values of `part` (an info line, a frame line, a part of one) that the reader knows; each of the others named
    once in the log."""
    if values.keys() <= names:
        return values
    for name in values.keys() - names:
        if f'{part}.{name}' not in _unknown:
            _unknown.add(f'{part}.{name}')
            logger.warning("A chunk's %s holds a field this reader does not know: %s", part, name)
    return {name: value for name, value in values.items() if name in names}


class RefusedError(Exception):
    """A chunk that does not play: nothing of it is read."""


class VersionError(RefusedError):
    """A chunk of a version this reader does not know, or with metadata and no version."""


class StraightMirrorError(RefusedError):
    """A chunk whose video is straight and still to be mirrored: a straight image has no mirror to do."""


def info_values(info: ChunkInfo) -> dict:
    """The layout's version and the chunk's info by field name, the depth alignment as a dict: the info line's and the
    tags' values."""
    return {'version': VERSION, **asdict(info)}


def _check_version(values: dict) -> None:
    """Refuses an info line's or the tags' values without a version, or with one higher than this reader's."""
    version: int | None = values.get('version')
    if version is None:
        raise VersionError('the chunk has metadata and no version: scripts/convert_recording.py converts its recording')
    if version > VERSION:
        raise VersionError(f'the chunk is version {version}, this reader knows up to {VERSION}')


def info_line(info: ChunkInfo) -> str:
    return json.dumps(info_values(info), allow_nan=False) + '\n'


INFO_FIELDS: frozenset[str] = frozenset(entry.name for entry in fields(ChunkInfo))
ALIGNMENT_FIELDS: frozenset[str] = frozenset(entry.name for entry in fields(DepthAlignment))
READINGS_FIELDS: frozenset[str] = frozenset(entry.name for entry in fields(FrameReadings))
FRAME_FIELDS: frozenset[str] = frozenset({'frame'} | {entry.name for entry in fields(FrameMetadata)})
TRACKLET_FIELDS: frozenset[str] = frozenset({'id', 'status', 'roi', 'age', 'track_id', 'keypoints'})     # an old recording's keypoints are skipped
POSE_FIELDS: frozenset[str] = frozenset({'box', 'points'})
PLAYER_FIELDS: frozenset[str] = frozenset({'track_id', 'status', 'roi', 'timestamp', 'created_at', 'last_active', 'device_id',
                                           'device_age'})
SOURCE_FRAME_FIELDS: frozenset[str] = frozenset(entry.name for entry in fields(SourceFrame))


def chunk_info(values: dict) -> ChunkInfo:
    """The info line's values as a `ChunkInfo`. Raises a `RefusedError`."""
    _check_version(values)
    values = dict(_known({name: value for name, value in values.items() if name != 'version'}, INFO_FIELDS, 'info line'))
    alignment: dict | None = values.pop('depth_alignment', None)
    depth_alignment: DepthAlignment | None = None
    if alignment is not None:
        alignment = _known(alignment, ALIGNMENT_FIELDS, 'depth alignment')
        depth_alignment = DepthAlignment(**{**alignment, 'color_size': tuple(alignment['color_size'])})
    info = ChunkInfo(**values, depth_alignment=depth_alignment)
    if info.straightened and info.mirror:
        raise StraightMirrorError('the chunk says straight and holds a mirror')
    return info


def tags_info(tags: dict[str, str]) -> ChunkInfo | None:
    """A chunk's info from its file's tags, as `merge_chunk` writes them, by their names in lower case; None for a
    chunk whose tags lack it. A value a chunk has no tag for takes its default. Raises a `RefusedError`."""
    values: dict = {}
    try:
        for name in ['version'] + [entry.name for entry in fields(ChunkInfo)]:
            text: str | None = tags.get(name)
            if text is not None:
                values[name] = text == 'True' if text in ('True', 'False') else json.loads(text)
        if not values:
            return None
        _check_version(values)
        if any(entry.name not in values for entry in fields(ChunkInfo) if entry.default is MISSING):
            return None
        return chunk_info(values)
    except (ValueError, TypeError, KeyError) as e:
        logger.warning('Chunk tags without its info: %s', e)
        return None


def info_beside(clip: Path) -> ChunkInfo | None:
    """The info line of the metadata beside an `.mp4` chunk's color clip, read alone; None when it has none. Raises a
    `RefusedError`."""
    beside: Path = metadata_beside(clip)
    if not beside.is_file():
        return None
    try:
        with beside.open(encoding='utf-8') as file:
            return chunk_info(json.loads(file.readline()))
    except (OSError, ValueError, TypeError, KeyError) as e:
        logger.warning('No info line beside %s: %s', clip.name, e)
        return None


def frame_line(number: int, frame: FrameMetadata) -> str:
    """The frame's line, JSON: a missing number (NaN) as null."""
    readings: dict | None = None
    if frame.readings is not None:
        readings = {name: _nullable(value) for name, value in asdict(frame.readings).items()}
    tracklets: list[dict] | None = None
    if frame.tracklets is not None:
        tracklets = [{'id': t.id, 'status': t.status.name, 'roi': [_nullable(v) for v in t.roi], 'age': t.age, 'track_id': t.track_id}
                     for t in frame.tracklets]
    players: dict[str, dict] | None = None
    if frame.players is not None:
        players = {str(slot): {'track_id': p.track_id, 'status': p.status.name, 'roi': [_nullable(v) for v in p.roi],
                               'timestamp': p.timestamp, 'created_at': p.created_at, 'last_active': p.last_active,
                               'device_id': p.device_id, 'device_age': p.device_age} for slot, p in frame.players.items()}
    poses: dict[str, dict] | None = None
    if frame.poses is not None:
        poses = {str(track_id): {'box': _rounded(box), 'points': _rounded(points)} for track_id, (box, points) in frame.poses.items()}
    return json.dumps({'frame': number, 'timestamp': frame.timestamp, 'readings': readings, 'video_latency': frame.video_latency,
                       'tracklets': tracklets, 'tracklet_latency': frame.tracklet_latency,
                       'poses': poses, 'pose_latency': frame.pose_latency,
                       'source_frame': asdict(frame.source_frame) if frame.source_frame is not None else None,
                       'players': players}, allow_nan=False) + '\n'


def _nullable(value: float) -> float | None:
    """A number, None for one that is missing."""
    return value if math.isfinite(value) else None


def _nullables(values: np.ndarray) -> list:
    """An array as lists, None for a number that is missing."""
    finite: np.ndarray = np.isfinite(values)
    if finite.all():
        return values.tolist()
    nullable: np.ndarray = values.astype(object)
    nullable[~finite] = None
    return nullable.tolist()


def _rounded(values: np.ndarray) -> list:
    """An array as lists at five decimals: a pose's coordinates and scores need no more."""
    return _nullables(np.round(values.astype(np.float64), 5))


def _number(value: float | None) -> float:
    """A line's number, NaN for null."""
    return value if value is not None else math.nan


def _readings(values: dict) -> FrameReadings:
    """A line's readings; a tilt or a roll that is null is NaN."""
    values = _known(values, READINGS_FIELDS, 'readings')
    return FrameReadings(**{**values, 'tilt': _number(values['tilt']), 'roll': _number(values['roll'])})


def _frame(values: dict, cam_id: int) -> FrameMetadata:
    values = _known(values, FRAME_FIELDS, 'frame line')
    timestamp: float = values['timestamp']
    readings: dict | None = values.get('readings')
    tracklets: list[dict] | None = values.get('tracklets')
    poses: dict[str, dict] | None = values.get('poses')
    source_frame: dict | None = values.get('source_frame')
    players: dict[str, dict] | None = values.get('players')
    for player in (players or {}).values():
        _known(player, PLAYER_FIELDS, 'player')
    for tracklet in tracklets or ():
        _known(tracklet, TRACKLET_FIELDS, 'tracklet')
    for pose in (poses or {}).values():
        _known(pose, POSE_FIELDS, 'pose')
    return FrameMetadata(
        timestamp,
        _readings(readings) if readings is not None else None,
        values.get('video_latency'),
        [CameraTracklet(cam_id=cam_id, id=t['id'], status=TrackingStatus[t['status']], roi=Rect(*(_number(v) for v in t['roi'])), age=t['age'], timestamp=timestamp,
                        track_id=t.get('track_id')) for t in tracklets] if tracklets is not None else None,
        values.get('tracklet_latency'),
        {int(track_id): (np.array(p['box'], dtype=np.float32), np.array(p['points'], dtype=np.float32)) for track_id, p in poses.items()}
        if poses is not None else None,
        values.get('pose_latency'),
        SourceFrame(**_known(source_frame, SOURCE_FRAME_FIELDS, 'source frame')) if source_frame is not None else None,
        {int(slot): _player(p, cam_id) for slot, p in players.items()} if players is not None else None)


def _player(values: dict, cam_id: int) -> Tracklet[None]:
    return Tracklet(cam_id, values['track_id'], timestamp=values['timestamp'], created_at=values['created_at'],
                    last_active=values['last_active'], status=TrackingStatus[values['status']],
                    roi=Rect(*(_number(v) for v in values['roi'])), device_id=values['device_id'], device_age=values['device_age'])


class FrameLines(Sequence[FrameMetadata]):
    """A chunk's frame lines, each parsed into its `FrameMetadata` when it is first read and kept."""

    def __init__(self, lines: list[str], cam_id: int) -> None:
        self._lines: list[str] = lines
        self._cam_id: int = cam_id
        self._frames: list[FrameMetadata | None] = [None] * len(lines)

    def __len__(self) -> int:
        return len(self._lines)

    @overload
    def __getitem__(self, index: int) -> FrameMetadata: ...
    @overload
    def __getitem__(self, index: slice) -> list[FrameMetadata]: ...

    def __getitem__(self, index: int | slice) -> FrameMetadata | list[FrameMetadata]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        frame: FrameMetadata | None = self._frames[index]
        if frame is None:
            frame = _frame(json.loads(self._lines[index]), self._cam_id)
            self._frames[index] = frame
        return frame


def parse_metadata(text: str, cam_id: int = 0) -> ChunkMetadata:
    """The info line and one `FrameMetadata` per following line, the tracklets of camera `cam_id`, each line
    parsed when it is first read (`FrameLines`). A last line that does not parse is left out: a chunk cut off
    by a crash stops there, and what came before it is good. Raises a `RefusedError`."""
    lines: list[str] = text.splitlines()
    info: ChunkInfo | None = None
    try:
        if lines:
            info = chunk_info(json.loads(lines[0]))
    except (ValueError, TypeError, KeyError) as e:
        logger.warning('Chunk metadata without its info line: %s', e)
        return ChunkMetadata(None, [])
    frame_lines: list[str] = lines[1:]
    while frame_lines:
        try:
            _frame(json.loads(frame_lines[-1]), cam_id)
            break
        except (ValueError, TypeError, KeyError) as e:
            logger.warning('Chunk metadata cut short: %s', e)
            frame_lines.pop()
    return ChunkMetadata(info, FrameLines(frame_lines, cam_id))


def _run(args: list[str]) -> bool:
    process: subprocess.Popen = popen(args, subprocess.DEVNULL, subprocess.DEVNULL, background=True)
    _, errors = process.communicate()
    if process.returncode != 0:
        logger.error('ffmpeg failed: %s', errors.decode(errors='replace').strip())
        return False
    return True


def metadata_args(metadata: Path, info: ChunkInfo | None) -> list[str]:
    """ffmpeg's arguments that attach `metadata` to a `.mkv` and put its info into the tags."""
    args: list[str] = ['-attach', str(metadata), '-metadata:s:t:0', f'mimetype={METADATA_MIMETYPE}']
    if info is not None:
        for key, value in info_values(info).items():
            text: str = json.dumps(value) if value is None or isinstance(value, (list, dict)) else str(value)
            args += ['-metadata', f'{key}={text}']
    return args


def merge_chunk(video: Path, depth: Path | None, confidence: Path | None, metadata: Path, output: Path) -> bool:
    """`video`, and `depth` and its `confidence` when the chunk has them, by stream copy into the `.mkv` at
    `output` in `Track`'s order, `metadata` attached and its info line in the tags. The parts are removed
    only when the file is there; False leaves them."""
    info: ChunkInfo | None = parse_metadata(metadata.read_text(encoding='utf-8')).info
    parts: list[Path] = [video] + ([depth] if depth is not None else []) + \
        ([confidence] if depth is not None and confidence is not None else [])     # no confidence without its depth
    inputs: list[str] = [arg for path in parts for arg in ('-i', str(path))]
    maps: list[str] = [arg for i in range(len(parts)) for arg in ('-map', f'{i}:v:0')]
    done: bool = _run(['-y', *inputs, *maps, '-c', 'copy', *metadata_args(metadata, info), str(output)])
    if done:
        for part in (video, depth, confidence, metadata):
            if part is not None:
                part.unlink(missing_ok=True)
    return done


def keep_chunk(video: Path, metadata: Path, output_folder: Path) -> bool:
    """`video` and `metadata` moved as they are into `output_folder`: an `.mp4` chunk; False when a move failed."""
    try:
        shutil.move(video, output_folder / video.name)
        shutil.move(metadata, output_folder / metadata.name)
    except OSError as e:
        logger.error('Chunk %s not kept: %s', video.name, e)
        return False
    return True


def metadata_beside(clip: Path) -> Path:
    """The metadata file beside an `.mp4` chunk's color clip: `0_M_001.jsonl` beside `0_C_001.mp4`."""
    name: tuple[int, int] | None = parse_name(clip.stem)
    if name is None:
        raise ValueError(f'Not a chunk file: {clip.name}')
    return clip.with_name(make_metadata_name(*name))


def metadata_text(path: Path) -> str | None:
    """A chunk's metadata as its lines: attached to its `.mkv`, or beside its `.mp4` clip; None when it has none. Raises
    OSError for a file that cannot be read."""
    if path.suffix != Container.MKV.value:
        beside: Path = metadata_beside(path)
        return beside.read_text(encoding='utf-8') if beside.is_file() else None
    data: bytes | None = read_attachment(path)
    return data.decode('utf-8').replace('\r\n', '\n') if data is not None else None


def read_metadata(path: Path, cam_id: int = 0) -> ChunkMetadata:
    """The metadata of a chunk; empty when it has none. Raises a `RefusedError`, and OSError for a file that cannot be
    read."""
    text: str | None = metadata_text(path)
    return parse_metadata(text, cam_id) if text is not None else ChunkMetadata(None, [])


def finish_unmerged(folders: list[Path], output_path: Path, container: Container = Container.MKV) -> None:
    """Finish what a crash left in the temp `folders` as `container`: a chunk with its color, its depth and its
    confidence when it has them, and its metadata. A track cut off mid-write has no playable file, so its merge
    fails and its parts stay."""
    for folder in folders:
        for metadata in folder.glob(f'*_{METADATA_LABEL}_*{METADATA_SUFFIX}'):
            try:
                _finish_unmerged_chunk(folder, metadata, output_path, container)
            except Exception:
                logger.exception('Chunk %s of %s not finished', metadata.name, folder.name)
        try:
            if not any(folder.iterdir()):
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            logger.exception('Temp folder %s not removed', folder)


def _finish_unmerged_chunk(folder: Path, metadata: Path, output_path: Path, container: Container) -> None:
    """One chunk a crash left in `folder`, by its metadata file, once all its image tracks are there."""
    name: tuple[int, int] | None = parse_name(metadata.stem)
    if name is None:
        return
    cam, chunk = name
    video, depth, confidence = (next(folder.glob(make_file_name(cam, track, chunk, '.*')), None)
                                for track in IMAGE_TRACKS)
    info: ChunkInfo | None = parse_metadata(metadata.read_text(encoding='utf-8')).info
    with_depth: bool = info is None or info.depth
    with_confidence: bool = info is not None and info.confidence
    if video is None or (depth is None and with_depth) or (confidence is None and with_confidence):
        return
    target: Path = output_path / folder.name
    target.mkdir(parents=True, exist_ok=True)
    logger.info('Finishing chunk %s of %s', metadata.name, folder.name)
    if container == Container.MP4:
        keep_chunk(video, metadata, target)
    else:
        merge_chunk(video, depth, confidence, metadata, target / make_chunk_name(cam, chunk))
