"""What ffprobe says about a clip: its first video stream's size, rate, exact frame count and range, and the
clip's tags."""

import json
from dataclasses import dataclass, field
from fractions import Fraction

from .process import FFPROBE, run


@dataclass(frozen=True)
class StreamInfo:
    """A video stream of a clip: its size (px), its frame rate (frames/s, 0 when the file does not say), its frames,
    the clip's comment tag (ClipWriter.comment), None when it has none, all its tags, by their names in lower case,
    and whether its stream is tagged full range (`pc`); untagged it is video range."""
    width: int
    height: int
    fps: float
    frames: int
    comment: str | None
    tags: dict[str, str] = field(default_factory=dict)
    full_range: bool = False


def _ffprobe(args: list[str], path: str) -> dict:
    try:
        out = run([*args, '-of', 'json', path], timeout=60, command=FFPROBE)
    except RuntimeError as e:
        raise RuntimeError(f'could not probe {path}: {e}') from e
    return json.loads(out)


def probe(path: str) -> StreamInfo:
    """The clip's first video stream. Its frames are the count the container stores (a plain mp4), else its packets
    counted (a fragmented mp4, mkv, raw streams), which reads the file without decoding it. Raises when ffprobe fails
    or the clip has no video stream."""
    select = ['-select_streams', 'v:0']
    info = _ffprobe([*select, '-show_entries', 'stream=nb_frames,r_frame_rate,width,height,color_range:format_tags'], path)
    streams = info.get('streams', [])
    if not streams:
        raise RuntimeError(f'no video stream in {path}')
    found = streams[0]
    stored = str(found.get('nb_frames', ''))
    if stored.isdigit() and int(stored) > 0:
        frames = int(stored)
    else:
        counted = _ffprobe([*select, '-count_packets', '-show_entries', 'stream=nb_read_packets'], path)
        packets = str((counted.get('streams') or [{}])[0].get('nb_read_packets', ''))
        frames = int(packets) if packets.isdigit() else 0
    fps = float(Fraction(found.get('r_frame_rate', '0/1'))) if found.get('r_frame_rate', '0/1') != '0/0' else 0.0
    tags: dict[str, str] = {str(key).lower(): str(value) for key, value in info.get('format', {}).get('tags', {}).items()}
    return StreamInfo(int(found['width']), int(found['height']), fps, frames, tags.get('comment'), tags,
                      found.get('color_range') == 'pc')
