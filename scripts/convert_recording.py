"""Converts a recording of the layout before, version 3, to the current layout (modules/recording/RECORDING.md), into a
new folder beside it, `<folder>_v<VERSION>`; the recording itself is only read. Version 3 kept a chunk as one `.mkv`,
its pictures as streams titled by their track and its lines as attached `.jsonl` files, or as the color's `.mp4` with
the lines' `.jsonl` files beside it.

Nothing is encoded: each picture stream is copied as it is into its track's `.mp4`, HEVC tagged `hvc1`. Each line
track's samples become the producers' rows, made by the producers' own row functions, and the captures get each
track's came flag and latency (a line track's from its sample; version 3 kept no latency for a sample that never came).
A `players` sample of a camera that held none and a `mask_slots` sample without a mask leave the track as not run.
Each converted chunk is compared with its source: each picture's packets and frames, the captures and each line
track's samples.

    python scripts/convert_recording.py FOLDER
"""
import json
import logging
import re
import shutil
import sys
import tempfile
from argparse import ArgumentParser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.camera import (MASK_SLOTS_TRACK, MASKS_TRACK, PLAYERS_TRACK, READINGS_TRACK, TRACKLETS_TRACK,  # noqa: E402
                            CameraTrackCodec, CameraTracklet, FrameReadings, MasksTrackCodec, Tracklet, TrackingStatus,
                            TrackletTrackCodec, mask_slot_row, player_row, readings_row, tracklet_row)
from modules.perception import POSES_TRACK, PoseTrackCodec, pose_row  # noqa: E402
from modules.recording import (VERSION, ChunkFiles, ChunkWriter, Row, SourceFrame, TrackHeader, TrackKind,  # noqa: E402
                               read_captures, read_line_samples)
from modules.utils import Rect  # noqa: E402
from modules.video import FFPROBE, run  # noqa: E402

FROM_VERSION: int = 3
TIMEOUT: float = 600.0      # s one ffmpeg call may take
CAPTURES: str = 'captures'
MKV_CHUNK: re.Pattern = re.compile(r'(\d+)_(\d{3})\.mkv')
MP4_CAPTURES: re.Pattern = re.compile(r'(\d+)_captures_(\d{3})\.jsonl')
CHUNK_FILE: re.Pattern = re.compile(r'\d+_(\w+_)?\d{3}\.(mkv|mp4|jsonl)')

# The line tracks as the producers declare them now, their columns among them, in the order a recorder writes them
LINE_HEADERS: dict[str, TrackHeader] = {header.name: header for codec in (CameraTrackCodec(True), TrackletTrackCodec(True),
                                                                          MasksTrackCodec(1), PoseTrackCodec())
                                        for header in codec.headers if header.kind == TrackKind.LINE}
ORDER: list[str] = [header.name for codec in (CameraTrackCodec(True), TrackletTrackCodec(True), MasksTrackCodec(1), PoseTrackCodec())
                    for header in codec.headers]


@dataclass
class Source:
    """A version 3 chunk of a camera: each picture track's file and stream, and each line track's file text,
    `captures` among them."""
    cam_id: int
    chunk: int
    pictures: dict[str, tuple[Path, str]] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Converted:
    """One chunk converted, against its source: each picture's frames and whether its packets are the same, the
    captures and each line track's samples."""
    name: str
    pictures: dict[str, tuple[int, int, bool]]
    captures: tuple[int, int]
    lines: dict[str, tuple[int, int]]

    @property
    def same(self) -> bool:
        return (all(a == b and same for a, b, same in self.pictures.values()) and self.captures[0] == self.captures[1]
                and all(a == b for a, b in self.lines.values()))


def streams(path: Path) -> list[dict[str, Any]]:
    """A file's streams as ffprobe sees them."""
    out: bytes = run(['-show_entries', 'stream=index,codec_type,codec_name:stream_tags=title,filename', '-of', 'json', str(path)],
                     timeout=TIMEOUT, command=FFPROBE)
    return json.loads(out)['streams']


def mkv_source(path: Path, cam_id: int, chunk: int) -> Source:
    """An `.mkv` chunk: its streams by title, its attachments dumped and read."""
    source = Source(cam_id, chunk)
    attachments: dict[int, str] = {}
    for stream in streams(path):
        tags: dict[str, str] = stream.get('tags', {})
        if stream['codec_type'] == 'video':
            source.pictures[tags['title']] = (path, f'0:{stream["index"]}')
        elif stream['codec_type'] == 'attachment':
            attachments[stream['index']] = tags['filename']
    with tempfile.TemporaryDirectory() as folder:
        dumps: list[str] = [arg for index in attachments for arg in (f'-dump_attachment:{index}', str(Path(folder) / f'{index}.jsonl'))]
        run(['-y', *dumps, '-i', str(path), '-t', '0', '-f', 'null', '-'], timeout=TIMEOUT)
        for index, name in attachments.items():
            source.texts[Path(name).stem] = (Path(folder) / f'{index}.jsonl').read_text(encoding='utf-8')
    return source


def mp4_source(folder: Path, cam_id: int, chunk: int) -> Source:
    """A chunk of `.mp4` and `.jsonl` files: its color's clip and the lines beside it."""
    source = Source(cam_id, chunk)
    for path in folder.glob(f'{cam_id}_*_{chunk:03d}.*'):
        track: str = path.stem[len(f'{cam_id}_'):-len(f'_{chunk:03d}')]
        if path.suffix == '.mp4':
            source.pictures[track] = (path, '0:v:0')
        elif path.suffix == '.jsonl':
            source.texts[track] = path.read_text(encoding='utf-8')
    return source


def sources(folder: Path) -> list[Source]:
    """Every chunk of a version 3 recording, by camera and chunk."""
    found: list[Source] = []
    for path in sorted(folder.iterdir()):
        if (match := MKV_CHUNK.fullmatch(path.name)) is not None:
            found.append(mkv_source(path, int(match[1]), int(match[2])))
        elif (match := MP4_CAPTURES.fullmatch(path.name)) is not None:
            found.append(mp4_source(folder, int(match[1]), int(match[2])))
    return found


def json_lines(text: str) -> tuple[dict, list[dict]]:
    """A version 3 line file: its first line, checked for the version, and the lines after it; a last line cut off is
    left out."""
    first, *rest = [line for line in text.splitlines() if line.strip()]
    values: dict = json.loads(first)
    if values.get('version') != FROM_VERSION:
        raise ValueError(f'a line file of version {values.get("version")}, not {FROM_VERSION}')
    lines: list[dict] = []
    for i, line in enumerate(rest):
        try:
            lines.append(json.loads(line))
        except ValueError:
            if i != len(rest) - 1:
                raise
    return values, lines


def num(value: Any) -> float:
    return float('nan') if value is None else float(value)


def rect(values: list) -> Rect:
    return Rect(*(num(v) for v in values))


def array(values: list) -> np.ndarray:
    return np.array([num(v) for v in np.ravel(np.array(values, dtype=object))], dtype=np.float64).reshape(np.shape(values))


def rows(track: str, value: Any, cam_id: int, timestamp: float) -> list[Row] | None:
    """A version 3 sample's value as the producer's rows now; None for a sample that leaves its track as not run."""
    if track == READINGS_TRACK:
        r, s = value.get('readings'), value.get('source_frame')
        readings = FrameReadings(num(r['tilt']), num(r['roll']), int(r['exposure']), int(r['iso'])) if r is not None else None
        return [readings_row(readings, SourceFrame(int(s['chunk']), int(s['number'])) if s is not None else None)]
    if track == TRACKLETS_TRACK:
        return [tracklet_row(CameraTracklet(cam_id, int(t['id']), TrackingStatus[t['status']], rect(t['roi']), int(t['age']),
                                            timestamp, t.get('track_id'))) for t in value]
    if track == PLAYERS_TRACK:
        if value is None:
            return None
        return [player_row(int(slot), Tracklet(cam_id, p['track_id'], timestamp=p['timestamp'], created_at=p['created_at'],
                                               last_active=p['last_active'], status=TrackingStatus[p['status']], roi=rect(p['roi']),
                                               device_id=p['device_id'], device_age=p['device_age']))
                for slot, p in sorted(value.items(), key=lambda item: int(item[0]))]
    if track == POSES_TRACK:
        return [pose_row(int(track_id), array(pose['box']), array(pose['points']))
                for track_id, pose in sorted(value.items(), key=lambda item: int(item[0]))]
    if track == MASK_SLOTS_TRACK:
        return [mask_slot_row(int(slot)) for slot in value['slots']]
    raise ValueError(f'no producer writes a line track {track}')


def picture_args(source: Path, stream: str, codec: str, target: Path) -> list[str]:
    return ['-n', '-i', str(source), '-map', stream, '-c', 'copy', '-map_metadata', '-1',
            *(['-tag:v', 'hvc1'] if codec == 'hevc' else []), str(target)]


def packets(path: Path, stream: str) -> list[str]:
    """A stream's packets, hashed, without the stream's index."""
    out: bytes = run(['-i', str(path), '-map', stream, '-c', 'copy', '-f', 'streamhash', '-hash', 'md5', '-'], timeout=TIMEOUT)
    return stream_hashes(out.decode())


def stream_hashes(text: str) -> list[str]:
    """ffmpeg's `-f streamhash` rows without the stream's index: `size,hash` in the layout with `#` header lines
    (`index, size, hash`), `type,hash` in the layout before (`index,type,MD5=hash`)."""
    hashes: list[str] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        fields: list[str] = [field.strip() for field in line.split(',')]
        hashes.append(','.join(fields[1:3]))
    return hashes


def frames(path: Path, stream: str) -> int:
    """A stream's frames, its packets counted."""
    index: str = stream.split(':', 1)[1]
    selected: str = index if index.isdigit() else 'v:0'
    out: bytes = run(['-select_streams', selected, '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0',
                      str(path)], timeout=TIMEOUT, command=FFPROBE)
    return int(out.decode().split()[0])


def convert_chunk(source: Source, output: Path) -> Converted:
    """One chunk into the folder `output`, compared with its source."""
    files = ChunkFiles(output, source.cam_id, source.chunk)
    info, captures = json_lines(source.texts[CAPTURES])
    pictures: dict[str, TrackHeader] = {h.name: h for h in (TrackHeader.from_json(values) for values in info['tracks'])}
    samples: dict[str, dict[float, dict]] = {}
    kept: dict[str, int] = {}               # each line track's samples that run it
    for track, text in source.texts.items():
        if track != CAPTURES:
            header, recorded = json_lines(text)
            if header['name'] not in LINE_HEADERS:
                raise ValueError(f'no producer writes a line track {header["name"]}')
            samples[track] = {line['timestamp']: line for line in recorded}
            kept[track] = sum(1 for line in recorded if not (track == PLAYERS_TRACK and line['value'] is None))
    if set(pictures) != set(source.pictures):
        raise ValueError(f'chunk {source.chunk} of camera {source.cam_id}: its info names {sorted(pictures)}, '
                         f'it holds {sorted(source.pictures)}')
    headers: list[TrackHeader] = sorted([*pictures.values(), *(LINE_HEADERS[track] for track in samples)],
                                        key=lambda h: ORDER.index(h.name) if h.name in ORDER else len(ORDER))
    writer = ChunkWriter(files, float(info['fps']), headers)
    try:
        for count, capture in enumerate(captures):
            if capture['frame'] != count:
                raise ValueError(f'capture {count} is frame {capture["frame"]}')
            timestamp: float = capture['timestamp']
            latencies: dict[str, float | None] = dict(capture['latency'])
            values: dict[str, list[Row]] = {}
            for track, by_time in samples.items():
                sample: dict | None = by_time.get(timestamp)
                found: list[Row] | None = rows(track, sample['value'], source.cam_id, timestamp) if sample is not None else None
                if sample is not None and found is not None:
                    values[track] = found
                    latencies[track] = sample['latency']
            mask_slots: dict | None = samples.get(MASK_SLOTS_TRACK, {}).get(timestamp)
            if mask_slots is not None and not mask_slots['value']['mask']:
                latencies.pop(MASKS_TRACK, None)                # the recorder's fill, not a mask
            writer.write(timestamp, values, latencies, {})
    finally:
        writer.close()
    if not captures:
        raise ValueError(f'chunk {source.chunk} of camera {source.cam_id} holds no capture')

    compared: dict[str, tuple[int, int, bool]] = {}
    codecs: dict[str, str] = {}
    for path in {path for path, _ in source.pictures.values()}:
        for stream in streams(path):
            if stream['codec_type'] == 'video':
                title: str = stream.get('tags', {}).get('title', '')
                codecs[title if path.suffix == '.mkv' else path.stem] = stream['codec_name']
    for track, (path, stream) in source.pictures.items():
        target: Path = files.picture(track)
        codec: str = codecs[track if path.suffix == '.mkv' else path.stem]
        run(picture_args(path, stream, codec, target), timeout=TIMEOUT)
        compared[track] = (frames(path, stream), frames(target, '0:v:0'), packets(path, stream) == packets(target, '0:v:0'))
    read: dict[str, tuple[int, int]] = {track: (kept[track], len(read_line_samples(files, track) or [])) for track in samples}
    return Converted(f'camera {source.cam_id} chunk {source.chunk}', compared, (len(captures), len(read_captures(files).lines)), read)


def convert(recording: Path) -> list[Converted]:
    """The recording's chunks into `<folder>_v<VERSION>` beside it, with the files beside them (its markers)."""
    output: Path = recording.with_name(f'{recording.name}_v{VERSION}')
    found: list[Source] = sources(recording)
    if not found:
        raise ValueError(f'{recording} holds no chunk of version {FROM_VERSION}')
    output.mkdir()
    for path in sorted(recording.iterdir()):
        if path.is_file() and CHUNK_FILE.fullmatch(path.name) is None:
            shutil.copy2(path, output / path.name)
    return [convert_chunk(source, output) for source in found]


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger(__name__)
    converted = convert(args.folder)
    for c in converted:
        pictures: str = ', '.join(f'{track} {a} -> {b} frames, packets {"the same" if same else "DIFFER"}'
                                  for track, (a, b, same) in c.pictures.items())
        lines: str = ', '.join(f'{track} {a} -> {b}' for track, (a, b) in c.lines.items())
        logger.info('%s/%s: %s; captures %d -> %d; samples %s: %s', args.folder.name, c.name, pictures, *c.captures, lines,
                    'same' if c.same else 'DIFFERS')
    return 0 if all(c.same for c in converted) else 1


if __name__ == '__main__':
    sys.exit(main())
