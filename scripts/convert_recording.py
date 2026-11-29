"""Converts a recording of the layouts before the version number to version 2 (modules/recording/RECORDING.md), into a
new folder beside it, `<folder>_v2`; the recording itself is only read.

Nothing is encoded: an `.mkv` chunk's streams and an `.mp4` chunk's clip are copied as they are, the metadata is
written anew. Each converted chunk is compared with its source: the same streams, packet for packet, frames and
metadata lines.

The layouts it reads, which have metadata and no `version`:

- `flip_h` is the mirror, toggled under `rotate90`: that transpose gives way to the app's mount, which for smile's
  (mount 90) is the turn with the mirror toggled. `flip_v` goes, as no host-flipped chunk has it.
- A chunk without `tracklets` holds those its lines have, as the camera delivered them. They are straightened and
  mirrored here as their frame is in the upload: by its recorded tilt and roll on the recorded lens, through the
  settings file's mount, projection, `view_tilt` and `tilt_correction` (`TiltCorrection`); by the mount alone where a
  camera of the settings file has no `tilt_correction`.
- A chunk without `poses` holds those its lines have: they are kept as they are, in the straight image already, and
  declared.

A recording of the layout before these, whose `flip_h` meant "mirrored before storing", converts wrong.

    python scripts/convert_recording.py FOLDER SETTINGS_FILE
"""
import json
import logging
import math
import shutil
import sys
import tempfile
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.camera import CameraTracklet, Projection, TiltCorrection, corrected_keypoints, corrected_roi, \
    mirror_keypoints, mirror_roi  # noqa: E402
from modules.recording.chunk import IMAGE_TRACKS, VERSION, ChunkInfo, Container, FrameMetadata, chunk_info, frame_line, info_line, \
    make_metadata_name, metadata_args, metadata_text, parse_metadata, parse_name, tags_info  # noqa: E402
from modules.video import probe, run  # noqa: E402

TIMEOUT: float = 600.0      # s one ffmpeg call may take


@dataclass(frozen=True)
class Converted:
    """One chunk converted, against its source: the streams, each one's frames, and the metadata lines."""
    name: str
    streams: tuple[int, int]            # source, copy
    frames: tuple[list[int], list[int]]
    lines: tuple[int, int]
    tracklets: int                      # frames with tracklets
    poses: int                          # frames with poses
    same_packets: bool

    @property
    def same(self) -> bool:
        return (self.same_packets and self.streams[0] == self.streams[1] and self.frames[0] == self.frames[1]
                and self.lines[0] == self.lines[1])


def tilt_correction(settings_file: Path, cam_id: int) -> TiltCorrection:
    """The camera's correction as the app's -sim makes it, from its settings file."""
    camera: dict = json.loads(settings_file.read_text(encoding='utf-8'))['setup']['camera']
    settings: dict = camera.get(f'cam_{cam_id}', camera)
    return TiltCorrection(settings.get('tilt_correction', False), settings.get('view_tilt', 0.0), settings.get('mount', 0),
                          Projection[settings.get('projection', Projection.PERSPECTIVE.name)])


def old_info(values: dict) -> ChunkInfo:
    """An old chunk's info line as today's info; the tracklets and the poses its lines hold are declared with them."""
    values = dict(values)
    if 'version' in values:
        raise ValueError(f'the chunk has a version already: {values["version"]}')
    if 'flip_h' in values:
        values['mirror'] = values.pop('flip_h') != values.pop('rotate90', False)
    values.pop('rotate90', None)
    values.pop('flip_v', None)
    if values.get('straightened') is not None:
        raise ValueError('the chunk says what its tracklets are in: not one of the old layouts')
    values['straightened'] = False          # the video's: it is copied as the camera delivered it
    return chunk_info({**values, 'version': VERSION})


def straight_tracklets(frame: FrameMetadata, info: ChunkInfo, correction: TiltCorrection) -> list[CameraTracklet] | None:
    """The frame's tracklets in the straight image, as the upload makes it: straightened by the frame's reprojection,
    then mirrored. `correction` follows the frames in their order, as a replay's does."""
    tilt, roll = (frame.readings.tilt, frame.readings.roll) if frame.readings is not None else (math.nan, math.nan)
    correction.update(tilt, roll, info.intrinsics, (info.width, info.height))
    if frame.tracklets is None:
        return None
    straight: list[CameraTracklet] = []
    for tracklet in frame.tracklets:
        roi, keypoints = tracklet.roi, tracklet.keypoints
        if correction.reprojection is not None:
            roi, keypoints = corrected_roi(roi, correction.reprojection), corrected_keypoints(keypoints, correction.reprojection)
        if info.mirror:
            roi, keypoints = mirror_roi(roi), mirror_keypoints(keypoints)
        straight.append(replace(tracklet, roi=roi, keypoints=keypoints))
    return straight


def new_metadata(text: str, cam_id: int, correction: TiltCorrection) -> tuple[str, ChunkInfo, int, int]:
    """An old chunk's metadata as version 2's, its info, and how many of its frames hold tracklets and how many poses."""
    first, _, rest = text.partition('\n')
    info: ChunkInfo = old_info(json.loads(first))
    lines: list[str] = []
    tracklets_held: int = 0
    poses_held: int = 0
    for number, frame in enumerate(parse_metadata(info_line(info) + rest, cam_id).frames):
        tracklets = straight_tracklets(frame, info, correction)
        tracklets_held += bool(tracklets)
        poses_held += bool(frame.poses)
        lines.append(frame_line(number, replace(frame, tracklets=tracklets)))
    info = replace(info, tracklets=tracklets_held > 0, poses=poses_held > 0)
    return info_line(info) + ''.join(lines), info, tracklets_held, poses_held


def stream_frames(chunk: Path, stream: int) -> int:
    return probe(str(chunk), stream).frames


def streams(chunk: Path) -> int:
    """The video streams the chunk has."""
    count: int = 0
    for track in IMAGE_TRACKS:
        try:
            probe(str(chunk), int(track))
        except RuntimeError:
            break
        count += 1
    return count


def packets(chunk: Path) -> bytes:
    """Each video stream's packets, hashed."""
    return run(['-i', str(chunk), '-map', '0:v', '-c', 'copy', '-f', 'streamhash', '-hash', 'md5', '-'], timeout=TIMEOUT)


def convert_chunk(source: Path, output: Path, correction: TiltCorrection) -> Converted:
    """One chunk into the folder `output`, compared with its source."""
    name = parse_name(source.stem)
    text: str | None = metadata_text(source)
    if name is None or not text:
        raise ValueError(f'{source.name} has no metadata: a version 1 clip needs no conversion')
    cam_id, chunk = name
    metadata, info, tracklets, poses = new_metadata(text, cam_id, correction)
    target: Path = output / source.name
    if source.suffix == Container.MKV.value:
        with tempfile.TemporaryDirectory() as folder:
            beside: Path = Path(folder) / make_metadata_name(cam_id, chunk)
            beside.write_text(metadata, encoding='utf-8')
            run(['-n', '-i', str(source), '-map', '0:v', '-c', 'copy', '-map_metadata', '-1', *metadata_args(beside, info), str(target)],
                timeout=TIMEOUT)
        if tags_info(probe(str(target)).tags) != info:
            raise ValueError(f'{target} reads another info from its tags')
    else:
        shutil.copy2(source, target)
        (output / make_metadata_name(cam_id, chunk)).write_text(metadata, encoding='utf-8')
    written: str | None = metadata_text(target)
    assert written is not None
    read = parse_metadata(written, cam_id)
    if read.info != info:
        raise ValueError(f'{target} reads another info from its metadata')
    count: tuple[int, int] = (streams(source), streams(target))
    return Converted(source.name, count, ([stream_frames(source, i) for i in range(count[0])], [stream_frames(target, i) for i in range(count[1])]),
                     (len(text.splitlines()) - 1, len(read.frames)), tracklets, poses, packets(source) == packets(target))


def convert(recording: Path, settings_file: Path) -> list[Converted]:
    """The recording's chunks into `<folder>_v2` beside it, with the files beside them (its markers)."""
    output: Path = recording.with_name(recording.name + '_v2')
    output.mkdir()
    corrections: dict[int, TiltCorrection] = {}
    converted: list[Converted] = []
    for path in sorted(recording.iterdir()):
        name = parse_name(path.stem)
        if path.suffix in (Container.MKV.value, Container.MP4.value) and name is not None:
            correction = corrections.setdefault(name[0], tilt_correction(settings_file, name[0]))
            converted.append(convert_chunk(path, output, correction))
        elif path.is_file() and name is None:
            shutil.copy2(path, output / path.name)
    return converted


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('settings_file', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger(__name__)
    converted = convert(args.folder, args.settings_file)
    for c in converted:
        logger.info('%s/%s: streams %d -> %d, frames %s -> %s, metadata lines %d -> %d, %d with tracklets, '
                    '%d with poses, packets %s: %s', args.folder.name,
                    c.name, *c.streams, *c.frames, *c.lines, c.tracklets, c.poses, 'the same' if c.same_packets else 'differ',
                    'same' if c.same else 'DIFFERS')
    return 0 if converted and all(c.same for c in converted) else 1


if __name__ == '__main__':
    sys.exit(main())
