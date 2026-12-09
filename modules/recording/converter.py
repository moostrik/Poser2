"""Converting a recording into today's layout: the machinery that knows no layout and no kind of track. A layout's
reader hands it the pictures to copy and writes the rows through `ChunkWriter`; the readers sit where they may import
the producers' codecs they read (`scripts/convert_recording.py`).

A picture is copied packet for packet (`copy_picture`), from one file or joined from several in order, and either
keeps its timestamps or has them rewritten to a rate: frame i at i / fps, its decode order kept. Every packet of the
copy is checked against its sources (`check_picture`): its data, and its timestamps, the same or i / fps with each
frame as far from its decode as in its source. A conversion writes into `<folder>.part`, renamed when it is whole
(`write_folder`)."""

import json
import logging
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from modules.video import FFPROBE, run

logger = logging.getLogger(__name__)

TIMEOUT: float = 1800.0             # s one ffmpeg or ffprobe call may take
PART: str = '.part'                 # a folder being written; renamed when it is whole
CODEC_TAGS: dict[str, str] = {'h264': 'avc1', 'hevc': 'hvc1'}     # an `.mp4` as every player takes it


class ConvertError(Exception):
    """A recording that is not converted, with why."""


@dataclass(frozen=True)
class Packet:
    """A picture's packet as stored: the MD5 of its data, and its presentation and decode times and duration, s."""
    data: str
    pts: Fraction
    dts: Fraction
    duration: Fraction


@dataclass(frozen=True)
class Stream:
    """A picture file's video stream: its codec and its packets in file order."""
    codec: str
    packets: list[Packet]


def read_stream(path: Path) -> Stream:
    """A file's video stream and its packets. Raises ConvertError where it has none."""
    out: bytes = run(['-select_streams', 'v:0', '-show_data_hash', 'MD5', '-show_entries',
                      'stream=codec_name,time_base:packet=data_hash,pts,dts,duration', '-of', 'json', str(path)],
                     timeout=TIMEOUT, command=FFPROBE)
    values: dict[str, Any] = json.loads(out)
    streams: list[dict[str, Any]] = values.get('streams', [])
    if not streams:
        raise ConvertError(f'{path.name} holds no video stream')
    time_base: Fraction = Fraction(str(streams[0]['time_base']))
    return Stream(str(streams[0]['codec_name']),
                  [Packet(str(p['data_hash']), int(p['pts']) * time_base, int(p['dts']) * time_base,
                          int(p.get('duration', 0)) * time_base) for p in values.get('packets', [])])


def _rate(fps: float) -> Fraction:
    return Fraction(fps).limit_denominator(1001)


def _timestamps(fps: Fraction) -> str:
    """The `setts` filter that stamps frame i at i / fps, its decode order and each frame's distance from its decode
    kept. Its expressions are in the input's time base (`TB`), whatever `time_base` says, from ffmpeg 9.1 on."""
    rate: str = f'({fps.numerator}/{fps.denominator})'
    return (f'setts=dts=(N-(STARTPTS-STARTDTS)/DURATION)/({rate}*TB)'
            f':pts=(N+(PTS-DTS-STARTPTS+STARTDTS)/DURATION)/({rate}*TB)'
            f':duration=1/({rate}*TB):time_base={fps.denominator}/{fps.numerator}')


def _concat_list(paths: Sequence[Path]) -> str:
    """ffmpeg's concat list of `paths`."""
    return ''.join("file '" + path.resolve().as_posix().replace("'", "'\\''") + "'\n" for path in paths)


def copy_picture(sources: Sequence[Path], target: Path, fps: float | None = None) -> None:
    """The pictures of `sources`, joined in order, into `target` by stream copy: their timestamps kept (one source
    only), or with `fps` frame i at i / fps. Then checked (`check_picture`). Raises ConvertError."""
    if fps is None and len(sources) != 1:
        raise ConvertError('pictures joined from several files are stamped at a rate')
    codec: str = read_stream(sources[0]).codec
    listing: Path = target.with_suffix('.txt')
    if len(sources) > 1:
        listing.write_text(_concat_list(sources), encoding='utf-8')
        inputs: list[str] = ['-f', 'concat', '-safe', '0', '-auto_convert', '0', '-i', str(listing)]
    else:
        inputs = ['-i', str(sources[0])]
    stamps: list[str] = []
    if fps is not None:
        rate: Fraction = _rate(fps)
        stamps = ['-bsf:v', _timestamps(rate), '-video_track_timescale', str(rate.numerator)]
    tag: list[str] = ['-tag:v', CODEC_TAGS[codec]] if codec in CODEC_TAGS else []
    try:
        run(['-n', *inputs, '-map', '0:v:0', '-c', 'copy', '-map_metadata', '-1', *stamps, *tag, '-movflags', '+faststart',
             str(target)], timeout=TIMEOUT)
    except RuntimeError as e:
        raise ConvertError(f'{target.name} not copied: {e}') from e
    finally:
        listing.unlink(missing_ok=True)
    check_picture(sources, target, fps)


def check_picture(sources: Sequence[Path], target: Path, fps: float | None = None) -> None:
    """`target` against `sources`: every packet's data the same in order, and its timestamps the same, or with `fps`
    frame i at i / fps, each packet's decode a frame after the last's and its presentation as many frames from its
    decode as in its source. Raises ConvertError where they differ."""
    source: list[Packet] = [packet for path in sources for packet in read_stream(path).packets]
    copied: list[Packet] = read_stream(target).packets
    if [p.data for p in copied] != [p.data for p in source]:
        raise ConvertError(f'{target.name}: its packets\' data differ from its source\'s')
    if fps is None:
        if [(p.pts, p.dts) for p in copied] != [(p.pts, p.dts) for p in source]:
            raise ConvertError(f'{target.name}: its timestamps differ from its source\'s')
        return
    frame: Fraction = 1 / _rate(fps)
    if sorted(p.pts for p in copied) != [i * frame for i in range(len(copied))]:
        raise ConvertError(f'{target.name}: its frames are not at i / {fps:g} s')
    if any(p.dts != copied[0].dts + i * frame for i, p in enumerate(copied)):
        raise ConvertError(f'{target.name}: its decode times are not a frame apart')
    if any((c.pts - c.dts) / frame != (s.pts - s.dts) / s.duration for c, s in zip(copied, source) if s.duration):
        raise ConvertError(f'{target.name}: a frame is shown at another place in its decode order than in its source')


def write_folder(output: Path, write: Callable[[Path], None]) -> Path:
    """`write` into `<output>.part`, renamed to `output` when it is whole; nothing is left where it fails. Raises
    FileExistsError where `output` is there."""
    if output.exists():
        raise FileExistsError(f'{output} is there')
    part: Path = output.with_name(output.name + PART)
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    try:
        write(part)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    part.rename(output)
    return output
