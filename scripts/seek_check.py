"""Does `StreamReader` land on the frame it seeks to? Judged on pictures, never on frame numbers.

For each picture track it reads the frames from the start, then seeks to frames at the start, around keyframes and,
on a stream whose timescale is 1 / fps, where 2k - 1 is and is not a multiple of the rate. Each seek's first frames
are matched, by a hash of the whole picture, against the frames read from the start, by the same decoder; the offset
is the matching frame's number minus the one sought. `--remux` also checks each color file remuxed as the hd_trio
research converter writes it (stamps rewritten to whole frames, a timescale of 1 / fps).

    python scripts/seek_check.py FILE_OR_RECORDING... [--decoders CPU iGPU] [--max 800] [--remux]
"""
import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from modules.video import FFPROBE, Hardware, PixelFormat, StreamReader, probe, run  # noqa: E402

AROUND: int = 3         # frames either side of the one sought that a match is looked for in
FOLLOWING: int = 3      # frames read after each seek
KEYFRAMES: int = 3      # keyframes after the first whose neighbors are sought
LOAD_SECONDS: float = 30.0


def pixel_format(path: Path) -> PixelFormat:
    """The track's pictures, by its file's name, as the recorder names them."""
    name: str = path.name.lower()
    if 'depth' in name:
        return PixelFormat.GRAY12
    if 'confidence' in name or 'mask' in name:
        return PixelFormat.GRAY
    return PixelFormat.COLOR


def stamps(path: Path) -> tuple[str, str, int, list[int]]:
    """The stream's codec, time base, B-frames, and its keyframes as frame numbers in display order."""
    info = json.loads(run(['-v', 'error', '-select_streams', 'v:0', '-show_entries',
                           'stream=codec_name,time_base,has_b_frames', '-of', 'json', str(path)], command=FFPROBE, timeout=60))
    stream = info['streams'][0]
    packets = json.loads(run(['-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=pts,flags', '-of', 'json',
                              str(path)], command=FFPROBE, timeout=120))['packets']
    order: list[int] = sorted(int(p['pts']) for p in packets if p.get('pts') not in (None, 'N/A'))
    index: dict[int, int] = {pts: i for i, pts in enumerate(order)}
    keys: list[int] = sorted(index[int(p['pts'])] for p in packets if 'K' in p.get('flags', '') and int(p['pts']) in index)
    return stream['codec_name'], stream['time_base'], int(stream.get('has_b_frames', 0)), keys


def read(path: Path, fmt: PixelFormat, decoder: Hardware, start: int, end: int) -> list[bytes]:
    """The hashes of frames `start` to `end` as `StreamReader` hands them over."""
    hashes: list[bytes] = []
    reader = StreamReader(0, 'track', lambda _c, _t, frame, _chunk, _n: hashes.append(
        hashlib.blake2b(np.ascontiguousarray(frame).data, digest_size=12).digest()),
        fmt == PixelFormat.COLOR, decoder, 10000.0, fmt)
    reader.load(str(path), 0, start, end)
    try:
        deadline: float = time.perf_counter() + LOAD_SECONDS
        while not reader.is_loaded() and not reader.has_failed() and time.perf_counter() < deadline:
            time.sleep(0.01)
        if not reader.is_loaded():
            raise RuntimeError(f'{path.name} did not load from frame {start}')
        reader.play()
        deadline = time.perf_counter() + LOAD_SECONDS + (end - start) / 20.0
        while reader.is_playing() and time.perf_counter() < deadline:
            time.sleep(0.01)
    finally:
        reader.stop()
        reader.join()
    return hashes


def targets(count: int, keys: list[int], fps: float, time_base: str, limit: int) -> list[int]:
    """The frames sought: the start, around keyframes, the middle, and on a 1 / fps timescale where 2k - 1 is a
    multiple of the rate and next to it."""
    found: set[int] = {1, 2, 3}
    for key in [k for k in keys if k > 0][:KEYFRAMES]:
        found |= {key - 1, key, key + 1}
    found.add(min(count, limit) // 2)
    rate: int = round(fps)
    if time_base == f'1/{rate}' and rate > 0:
        whole: list[int] = [k for k in range(1, limit) if (2 * k - 1) % rate == 0]
        for k in whole[:3]:
            found |= {k - 1, k, k + 1}
    return sorted(k for k in found if 0 < k < min(count, limit) - FOLLOWING)


def offset(reference: list[bytes], k: int, picture: bytes) -> str:
    """Which frame near `k` the picture is, as an offset; '?' where frames near it look the same, 'none' where none
    does."""
    near: list[int] = [j - k for j in range(max(0, k - AROUND), min(len(reference), k + AROUND + 1)) if reference[j] == picture]
    if not near:
        return 'none'
    return f'{near[0]:+d}' if len(near) == 1 else '?'


def check(path: Path, decoder: Hardware, limit: int) -> None:
    fmt: PixelFormat = pixel_format(path)
    info = probe(str(path))
    codec, time_base, b_frames, keys = stamps(path)
    sought: list[int] = targets(info.frames, keys, info.fps, time_base, limit)
    reference: list[bytes] = read(path, fmt, decoder, 0, max(sought) + AROUND + 1)
    results: list[str] = []
    for k in sought:
        got: list[bytes] = read(path, fmt, decoder, k, k + FOLLOWING)
        first: str = offset(reference, k, got[0]) if got else 'empty'
        steady: bool = all(offset(reference, k + i, got[i]) == first for i in range(1, len(got)))
        results.append(f'{k}:{first}' + ('' if steady else '!'))
    off: int = sum(1 for r in results if not r.split(':')[1].startswith('+0'))
    print(f'| {path.parent.name}/{path.name} | {codec} | {b_frames} | {time_base} | {info.fps:g} | {decoder.name} '
          f'| {len(results) - off} of {len(results)} | {" ".join(results)} |', flush=True)


def remuxed(path: Path, folder: Path) -> Path:
    """`path` remuxed as the hd_trio research converter joins its clips: stamps to whole frames, timescale 1 / fps."""
    fps: float = probe(str(path)).fps
    output: Path = folder / f'remuxed_{path.parent.name}_{path.name}'
    timestamps: str = ('setts=dts=N-(STARTPTS-STARTDTS)/DURATION:pts=N+(PTS-DTS-STARTPTS+STARTDTS)/DURATION'
                       f':duration=1:time_base=1/{fps:g}')
    run(['-y', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-c', 'copy', '-bsf:v', timestamps,
         '-video_track_timescale', f'{fps:g}', '-movflags', '+faststart', str(output)], timeout=300)
    return output


def files(sources: list[Path]) -> list[Path]:
    """The picture tracks: each file given, and the first chunk of each track of each recording folder given."""
    found: list[Path] = []
    for source in sources:
        if source.is_file():
            found.append(source)
        else:
            found += sorted(p for p in source.glob('*_000.mp4'))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sources', nargs='+', type=Path, help='a picture track\'s file, or a recording\'s folder')
    parser.add_argument('--decoders', nargs='+', default=['CPU'], choices=[h.name for h in Hardware if h != Hardware.AUTO])
    parser.add_argument('--max', type=int, default=800, help='the highest frame sought')
    parser.add_argument('--remux', action='store_true', help='also check each color file remuxed as the converter does')
    args = parser.parse_args()
    print('| File | Codec | B-frames | Time base | fps | Decoder | Exact | Seeks (frame:offset, ! the next frames differ) |')
    print('|---|---|---|---|---|---|---|---|', flush=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for path in files(args.sources):
            checked: list[Path] = [path]
            if args.remux and pixel_format(path) == PixelFormat.COLOR:
                checked.append(remuxed(path, Path(folder)))
            for each in checked:
                for name in args.decoders:
                    try:
                        check(each, Hardware[name], args.max)
                    except Exception as e:
                        print(f'| {each.name} | {name} | failed: {e} |', flush=True)


if __name__ == '__main__':
    main()
