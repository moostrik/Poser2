"""Converts a recording of version 2 to the current layout (modules/recording/RECORDING.md), into a new folder beside it,
`<folder>_v<VERSION>`; the recording itself is only read.

Nothing is encoded: an `.mkv` chunk's streams and an `.mp4` chunk's clip are copied as they are, each stream titled by
its track (color, depth, confidence), and the metadata is split into the tracks' lines as the producers write them:
the captures (the color's latency; the depth's was not kept), the camera's readings, its tracklets and the players it held, and the poses. Each converted chunk is
compared with its source: the same streams, packet for packet, frames, and captures.

    python scripts/convert_recording.py FOLDER
"""
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.camera import (COLOR_TRACK, DEPTH_TRACK, PLAYERS_TRACK, READINGS_TRACK, TRACKLETS_TRACK,  # noqa: E402
                            CameraTrackCodec, TrackletTrackCodec)
from modules.perception import POSES_TRACK, PoseTrackCodec  # noqa: E402
from modules.recording import LineSample, TrackHeader, TrackKind  # noqa: E402
from modules.recording.chunk import CAPTURES, LINE_SUFFIX, VERSION, ChunkInfo, Container, capture_line, header_line, info_line, \
    make_chunk_name, make_track_name, merge_args, parse_name, read_captures, sample_line, tags_headers  # noqa: E402
from modules.video import FFPROBE, popen, probe, run  # noqa: E402

FROM_VERSION: int = 2
TIMEOUT: float = 600.0      # s one ffmpeg call may take


@dataclass(frozen=True)
class Converted:
    """One chunk converted, against its source: the streams, each one's frames, and the captures."""
    name: str
    streams: tuple[int, int]            # source, copy
    frames: tuple[list[int], list[int]]
    captures: tuple[int, int]
    same_packets: bool

    @property
    def same(self) -> bool:
        return (self.same_packets and self.streams[0] == self.streams[1] and self.frames[0] == self.frames[1]
                and self.captures[0] == self.captures[1])


def metadata_text(source: Path) -> str:
    """A version 2 chunk's metadata: the `.mkv`'s one attachment, or the file beside the `.mp4`, `<cam>_M_<chunk>`."""
    if source.suffix == Container.MP4.value:
        name = parse_name(source.stem)
        assert name is not None
        return source.with_name(f'{name[0]}_M_{name[1]:03d}{LINE_SUFFIX}').read_text(encoding='utf-8')
    with tempfile.TemporaryDirectory() as folder:
        dumped: Path = Path(folder) / 'metadata.jsonl'
        process: subprocess.Popen = popen(['-dump_attachment:t:0', str(dumped), '-i', str(source), '-f', 'null', '-'],
                                          subprocess.DEVNULL, subprocess.DEVNULL)
        process.communicate(timeout=TIMEOUT)
        if not dumped.is_file():
            raise ValueError(f'{source.name} has no metadata: a version 1 clip needs no conversion')
        return dumped.read_text(encoding='utf-8').replace('\r\n', '\n')


def headers(info: dict) -> tuple[list[TrackHeader], list[TrackHeader]]:
    """The picture and line tracks a version 2 chunk holds, as the producers declare them, the pictures with their info."""
    depth: bool = bool(info.get('depth')) and bool(info.get('confidence'))
    camera: list[TrackHeader] = CameraTrackCodec(depth).headers
    held: list[TrackHeader] = [*camera]
    if info.get('tracklets'):
        held += TrackletTrackCodec(bool(info.get('players'))).headers
    if info.get('poses'):
        held += PoseTrackCodec().headers
    color: dict[str, Any] = {'width': info['width'], 'height': info['height'], 'intrinsics': info['intrinsics'],
                             'mirror': info['mirror'], 'straightened': info['straightened']}
    infos: dict[str, dict[str, Any]] = {COLOR_TRACK: color,
                                        DEPTH_TRACK: {'alignment': info.get('depth_alignment'), 'step': info.get('depth_step_mm', 3)}}
    pictures: list[TrackHeader] = [h.with_info(infos.get(h.name, {})) for h in held if h.kind == TrackKind.PICTURE]
    return pictures, [h for h in held if h.kind == TrackKind.LINE]


def split_lines(text: str) -> tuple[ChunkInfo, list[TrackHeader], dict[str, str]]:
    """A version 2 chunk's metadata as the tracks' lines: its info, its picture headers and each line track's file text,
    `captures` among them."""
    first, *rest = text.splitlines()
    info: dict = json.loads(first)
    if info.get('version') != FROM_VERSION:
        raise ValueError(f'the chunk is version {info.get("version")}, not {FROM_VERSION}')
    pictures, line_tracks = headers(info)
    chunk_info: ChunkInfo = ChunkInfo(float(info['fps']), tuple(pictures))
    texts: dict[str, list[str]] = {CAPTURES: [info_line(chunk_info)], **{h.name: [header_line(h)] for h in line_tracks}}
    for line in rest:
        if not line.strip():
            continue
        frame: dict = json.loads(line)
        t: float = frame['timestamp']
        latencies: dict[str, float | None] = {h.name: frame.get('video_latency') if h.name == COLOR_TRACK else None
                                              for h in pictures}      # version 2 kept the color's latency only
        texts[CAPTURES].append(capture_line(frame['frame'], t, latencies))
        texts[READINGS_TRACK].append(sample_line(LineSample(t, frame.get('video_latency'),
                                                            {'readings': frame.get('readings'), 'source_frame': frame.get('source_frame')})))
        if TRACKLETS_TRACK in texts and frame.get('tracklets') is not None:
            latency = frame.get('tracklet_latency')
            texts[TRACKLETS_TRACK].append(sample_line(LineSample(t, latency, frame['tracklets'])))
            if PLAYERS_TRACK in texts:
                texts[PLAYERS_TRACK].append(sample_line(LineSample(t, latency, frame.get('players'))))
        if POSES_TRACK in texts and frame.get('poses') is not None:
            texts[POSES_TRACK].append(sample_line(LineSample(t, frame.get('pose_latency'), frame['poses'])))
    return chunk_info, line_tracks, {name: ''.join(lines) for name, lines in texts.items()}


def frames(chunk: Path) -> list[int]:
    """Each video stream's frames, its packets counted."""
    out: bytes = run(['-select_streams', 'v', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0',
                      str(chunk)], timeout=TIMEOUT, command=FFPROBE)
    return [int(line) for line in out.decode().split() if line.strip()]


def packets(chunk: Path) -> list[str]:
    """Each video stream's packets, hashed, without the stream's index."""
    out: bytes = run(['-i', str(chunk), '-map', '0:v', '-c', 'copy', '-f', 'streamhash', '-hash', 'md5', '-'], timeout=TIMEOUT)
    return [line.split(',', 1)[1] for line in out.decode().splitlines() if line.strip()]


def convert_chunk(source: Path, output: Path) -> Converted:
    """One chunk into the folder `output`, compared with its source."""
    name = parse_name(source.stem)
    if name is None:
        raise ValueError(f'{source.name} is no chunk')
    cam_id, chunk = name
    info, line_tracks, texts = split_lines(metadata_text(source))
    source_frames: list[int] = frames(source)
    with tempfile.TemporaryDirectory() as folder:
        lines: list[tuple[str, Path]] = []
        for track, text in texts.items():
            path: Path = Path(folder) / make_track_name(cam_id, track, chunk, LINE_SUFFIX)
            path.write_text(text, encoding='utf-8')
            lines.append((track, path))
        if source.suffix == Container.MKV.value:
            target: Path = output / make_chunk_name(cam_id, chunk)
            names: list[str] = [header.name for header in info.pictures]
            if len(names) != len(source_frames):
                raise ValueError(f'{source.name} has {len(source_frames)} streams, its info names {len(names)}')
            run(['-n', '-i', str(source), '-map', '0:v', '-c', 'copy', '-map_metadata', '-1',
                 *merge_args(names, lines, info, line_tracks), str(target)], timeout=TIMEOUT)
            held: list[TrackHeader] | None = tags_headers(probe(str(target)).tags)
            if held is None or [h.name for h in held] != [h.name for h in (*info.pictures, *line_tracks)]:
                raise ValueError(f'{target} reads other headers from its tags')
        else:
            target = output / make_track_name(cam_id, COLOR_TRACK, chunk, Container.MP4.value)
            shutil.copy2(source, target)
            for _, path in lines:
                shutil.copy2(path, output / path.name)
    written = read_captures(target)
    target_frames: list[int] = frames(target)
    return Converted(target.name, (len(source_frames), len(target_frames)), (source_frames, target_frames),
                     (len(texts[CAPTURES].splitlines()) - 1, len(written.lines)), packets(source) == packets(target))


def convert(recording: Path) -> list[Converted]:
    """The recording's chunks into `<folder>_v<VERSION>` beside it, with the files beside them (its markers)."""
    output: Path = recording.with_name(f'{recording.name}_v{VERSION}')
    output.mkdir()
    converted: list[Converted] = []
    for path in sorted(recording.iterdir()):
        name = parse_name(path.stem)
        if path.suffix in (Container.MKV.value, Container.MP4.value) and name is not None:
            converted.append(convert_chunk(path, output))
        elif path.is_file() and name is None:
            shutil.copy2(path, output / path.name)
    return converted


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger(__name__)
    converted = convert(args.folder)
    for c in converted:
        logger.info('%s/%s: streams %d -> %d, frames %s -> %s, captures %d -> %d, packets %s: %s', args.folder.name, c.name,
                    *c.streams, *c.frames, *c.captures, 'the same' if c.same_packets else 'differ', 'same' if c.same else 'DIFFERS')
    return 0 if converted and all(c.same for c in converted) else 1


if __name__ == '__main__':
    sys.exit(main())
