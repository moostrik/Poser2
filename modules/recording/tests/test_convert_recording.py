"""The converter (`scripts/convert_recording.py`) on one small chunk of each layout it reads, made from a chunk recorded
here: an `.mkv` without the flags `rotate90` and `flip_v`, one with them, and an `.mp4` with its metadata beside."""

import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from modules import video
from modules.camera import CameraFrame, CameraTracklet, FrameType, Projection, Reprojection, TiltCorrection, corrected_roi, mirror_roi
from modules.recording import Container, Track, read_metadata
from modules.recording.chunk import VersionError, metadata_text, tags_info
from modules.recording.tests.recordings import FPS, cam_frame, cam_tracklets, poses, record
from modules.utils import Rect

from scripts.convert_recording import convert

COUNT: int = 12
OLD_FIELDS: tuple[str, ...] = ('version', 'straightened', 'tracklets', 'poses', 'depth_step_mm')     # not in the old layouts


def settings_file(root: Path, camera: dict) -> Path:
    path = root / 'settings.json'
    path.write_text(json.dumps({'setup': {'camera': camera}}), encoding='utf-8')
    return path


FLOW: dict = {'cam_0': {'mount': 0, 'projection': 'PERSPECTIVE', 'tilt_correction': True, 'view_tilt': 5.0}}
SMILE: dict = {'mount': 90, 'projection': 'PERSPECTIVE'}


def feed(rec) -> None:
    for i in range(COUNT):
        t: float = 100.0 + i / FPS
        frame = cam_frame(0, i * 20, t)
        assert frame.readings is not None
        rec.submit_frame(replace(frame, readings=replace(frame.readings, tilt=-20.0 + i)))
        if Track.DEPTH in rec.settings.tracks:
            rec.submit_frame(CameraFrame(0, FrameType.DEPTH, np.full((120, 160), 3000, np.uint16), t,
                                         confidence=np.full((120, 160), 200, np.uint8)))
        rec.submit_tracklets(cam_tracklets(0, t))
        rec.expect_poses(0, t, True)
        rec.submit_poses(poses(t), t + 0.05)
        time.sleep(0.003)


def old_line(line: str, flags: dict) -> str:
    """A version 2 info line as an old layout's: the mirror as `flags`, without the fields it did not have."""
    values: dict = json.loads(line)
    for name in (*OLD_FIELDS, 'mirror'):
        values.pop(name, None)
    return json.dumps({**values, **flags})


def without_poses(line: str) -> str:
    return json.dumps({**json.loads(line), 'poses': None, 'pose_latency': None})


def age(recording: Path, flags: dict, with_poses: bool) -> Path:
    """The recording's one chunk rewritten as an old layout's, its lines' poses kept or taken out; its file."""
    chunk = next(p for p in recording.iterdir() if p.suffix in ('.mkv', '.mp4'))
    text = metadata_text(chunk)
    assert text is not None
    first, _, rest = text.partition('\n')
    line: str = old_line(first, flags)
    if not with_poses:
        rest = ''.join(without_poses(frame) + '\n' for frame in rest.splitlines())
    beside = recording / '0_M_000.jsonl'
    beside.write_text(line + '\n' + rest, encoding='utf-8')
    if chunk.suffix == '.mp4':
        return chunk
    old = recording / 'old.mkv'
    tags: list[str] = [arg for key, value in json.loads(line).items()
                       for arg in ('-metadata', f'{key}={json.dumps(value) if value is None or isinstance(value, (list, dict)) else value}')]
    video.run(['-i', str(chunk), '-map', '0:v', '-c', 'copy', '-map_metadata', '-1', '-attach', str(beside),
               '-metadata:s:t:0', 'mimetype=application/x-ndjson', *tags, str(old)])
    beside.unlink()
    chunk.unlink()
    old.rename(chunk)
    return chunk


def straight(reprojection: Reprojection | None, roi: Rect, mirror: bool) -> Rect:
    if reprojection is not None:
        roi = corrected_roi(roi, reprojection)
    return mirror_roi(roi) if mirror else roi


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class ConvertTest(unittest.TestCase):
    def converted(self, flags: dict, camera: dict, container: Container = Container.MKV,
                  correction: TiltCorrection | None = None, mirror: bool = False, with_poses: bool = True) -> None:
        """A recording made old with `flags` and converted with `camera`'s settings: compared with its source, its
        tracklets straightened as `correction` straightens its frames, then mirrored as `mirror`, and its poses as they were."""
        tracks = [Track.VIDEO, Track.DEPTH] if container == Container.MKV else [Track.VIDEO]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, tracks, 1, feed, container=container, expect=(True, True))
            old: Path = age(recording, flags, with_poses)
            (recording / 'in_out.json').write_text('{"in": 0.25, "out": 0.5}', encoding='utf-8')
            with self.assertRaises(VersionError):
                read_metadata(old)
            before = {p.name: p.read_bytes() for p in recording.iterdir()}
            text = metadata_text(old)
            assert text is not None
            source = [json.loads(line) for line in text.splitlines()[1:]]

            results = convert(recording, settings_file(root, camera))
            output = recording.with_name(recording.name + '_v2')
            self.assertEqual({p.name: p.read_bytes() for p in recording.iterdir()}, before)       # the source as it was
            self.assertEqual(sorted(p.name for p in output.iterdir()), sorted(before))
            self.assertEqual((output / 'in_out.json').read_bytes(), before['in_out.json'])
            metadata = read_metadata(output / old.name)
            new_text = metadata_text(output / old.name)
            assert new_text is not None
            lines = [json.loads(line) for line in new_text.splitlines()[1:]]
            frames = list(metadata.frames)
            tags = tags_info(video.probe(str(output / old.name)).tags)
            with self.assertRaises(FileExistsError):         # never over a folder that is there
                convert(recording, settings_file(root, camera))

        self.assertEqual([result.same for result in results], [True])
        self.assertEqual((results[0].lines, results[0].frames[0]), ((COUNT, COUNT), [COUNT] * (3 if container == Container.MKV else 1)))
        assert metadata.info is not None
        self.assertEqual((metadata.info.mirror, metadata.info.tracklets, metadata.info.poses, metadata.info.straightened,
                          metadata.info.depth_step_mm), (mirror, True, with_poses, False, 3))
        self.assertEqual(results[0].poses, COUNT if with_poses else 0)
        self.assertEqual(tags, metadata.info if container == Container.MKV else None)
        for values, line, frame in zip(source, lines, frames, strict=True):
            self.assertEqual((frame.timestamp, frame.video_latency, frame.tracklet_latency),
                             (values['timestamp'], values['video_latency'], values['tracklet_latency']))
            self.assertEqual(values['poses'] is not None, with_poses)
            self.assertEqual(frame.poses is not None, with_poses)
            self.assertEqual((line['poses'], line['pose_latency']), (values['poses'], values['pose_latency']))
            reprojection: Reprojection | None = None
            if correction is not None:
                correction.update(values['readings']['tilt'], values['readings']['roll'], metadata.info.intrinsics, (320, 240))
                reprojection = correction.reprojection
            assert frame.tracklets is not None
            tracklet: CameraTracklet = frame.tracklets[0]
            expected = straight(reprojection, Rect(*values['tracklets'][0]['roi']), mirror)
            self.assertNotEqual(tracklet.roi, Rect(*values['tracklets'][0]['roi']))
            for got, wanted in zip((tracklet.roi.x, tracklet.roi.y, tracklet.roi.width, tracklet.roi.height),
                                   (expected.x, expected.y, expected.width, expected.height)):
                self.assertAlmostEqual(got, wanted, places=12)

    def test_a_chunk_with_flip_h(self) -> None:
        self.converted({'flip_h': True}, FLOW, correction=TiltCorrection(True, 5.0, 0, Projection.PERSPECTIVE), mirror=True)

    def test_a_chunk_with_flip_h_rotate90_and_flip_v(self) -> None:
        self.converted({'flip_h': True, 'rotate90': False, 'flip_v': False}, FLOW,
                       correction=TiltCorrection(True, 5.0, 0, Projection.PERSPECTIVE), mirror=True)

    def test_a_chunk_whose_lines_hold_no_poses_declares_none(self) -> None:
        self.converted({'flip_h': True}, FLOW, correction=TiltCorrection(True, 5.0, 0, Projection.PERSPECTIVE), mirror=True,
                       with_poses=False)

    def test_an_mp4_chunk_of_smile_s_transpose(self) -> None:
        """`rotate90` toggles the mirror, and the tracklets turn with the mount alone."""
        self.converted({'flip_h': False, 'rotate90': True, 'flip_v': False}, SMILE, Container.MP4,
                       TiltCorrection(False, mount=90), mirror=True)


if __name__ == '__main__':
    unittest.main()
