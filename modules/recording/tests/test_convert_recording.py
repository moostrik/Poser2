"""The converter (`scripts/convert_recording.py`) on the kept version 2 chunk, an `.mkv` of color, depth and confidence
with its tracklets and poses, and on an `.mp4` of version 2 made from it, its metadata beside: the source kept as it
was, the converted chunk's streams titled, its line tracks attached or beside, the captures with the color's latency
and none of the depth's, and played by the player through the camera's codec."""

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from modules import video
from modules.camera import (COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, READINGS_TRACK, TRACKLETS_TRACK, CameraTrackInfo,
                            FrameType, line_readings)
from modules.perception import POSES_TRACK
from modules.recording import Capture, Container, read_captures, read_line_track
from modules.recording.chunk import CAPTURES, LINE_SUFFIX, make_chunk_name, make_track_name, tags_headers
from modules.recording.tests.recordings import DEPTH_CAMERA, POSES, TRACKLETS, headers, player

from scripts.convert_recording import convert

KEPT: Path = Path(__file__).parent / 'version_2' / '0_000.mkv'       # made by the version 2 recorder
COUNT: int = 10
LINES: tuple[str, ...] = (READINGS_TRACK, TRACKLETS_TRACK, POSES_TRACK)


def metadata(chunk: Path) -> str:
    """A version 2 `.mkv`'s one attachment, as ffmpeg dumps it."""
    with tempfile.TemporaryDirectory() as folder:
        dumped = Path(folder) / 'metadata.jsonl'
        video.run(['-y', '-dump_attachment:t:0', str(dumped), '-i', str(chunk), '-t', '0', '-f', 'null', '-'])
        return dumped.read_text(encoding='utf-8').replace('\r\n', '\n')


def mp4_of(chunk: Path, folder: Path) -> None:
    """A version 2 `.mp4` chunk made of `chunk`: its color as `0_C_000.mp4`, its metadata beside as `0_M_000.jsonl`,
    without depth."""
    video.run(['-y', '-i', str(chunk), '-map', '0:v:0', '-c', 'copy', '-map_metadata', '-1', str(folder / '0_C_000.mp4')])
    first, *rest = metadata(chunk).splitlines()
    info: dict = json.loads(first) | {'depth': False, 'confidence': False}
    (folder / '0_M_000.jsonl').write_text('\n'.join([json.dumps(info), *rest]) + '\n', encoding='utf-8')


def played(root: Path, folder: str) -> list[Capture]:
    """The first captures of `root`'s recording `folder` the player hands over, the camera's, tracklets' and poses'."""
    play = player(root, 1, headers([DEPTH_CAMERA, TRACKLETS, POSES]))
    play.settings.folder = folder
    captures: list[Capture] = []
    play.add_capture_callback(captures.append)
    play.start()
    try:
        deadline = time.perf_counter() + 10.0
        while len(captures) < COUNT and time.perf_counter() < deadline:
            time.sleep(0.01)
    finally:
        play.settings.stop = True
        play.stop()
    return captures[:COUNT]


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class ConvertTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root: Path = Path(folder.name)
        self.recording: Path = self.root / 'recordings' / 'take'
        self.recording.mkdir(parents=True)
        (self.recording / 'in_out.json').write_text('{"in": 0.25, "out": 0.5}', encoding='utf-8')

    def convert(self) -> Path:
        """The recording converted, its source kept as it was and never converted over a folder that is there; the
        converted folder, under the source's name in another root's recordings for the player."""
        before = {p.name: p.read_bytes() for p in self.recording.iterdir()}
        results = convert(self.recording)
        self.assertEqual({p.name: p.read_bytes() for p in self.recording.iterdir()}, before)
        self.assertTrue(results and all(result.same for result in results), results)
        with self.assertRaises(FileExistsError):
            convert(self.recording)
        output = self.recording.with_name('take_v3')
        self.assertEqual((output / 'in_out.json').read_bytes(), before['in_out.json'])
        return output

    def test_an_mkv_chunk(self) -> None:
        shutil.copy2(KEPT, self.recording / KEPT.name)
        source = [json.loads(line) for line in metadata(KEPT).splitlines()[1:]]
        output = self.convert()
        chunk = output / make_chunk_name(0, 0)
        self.assertEqual(sorted(p.name for p in output.iterdir()), sorted([chunk.name, 'in_out.json']))
        held = tags_headers(video.probe(str(chunk), COLOR_TRACK).tags)
        assert held is not None
        self.assertEqual([h.name for h in held], [COLOR_TRACK, DEPTH_TRACK, CONFIDENCE_TRACK, *LINES])
        for track in (COLOR_TRACK, DEPTH_TRACK, CONFIDENCE_TRACK):
            self.assertEqual(video.probe(str(chunk), track).frames, COUNT)
        for name in (CAPTURES, *LINES):
            self.assertIsNotNone(video.read_attachment(chunk, f'{name}{LINE_SUFFIX}'), name)
        captures = read_captures(chunk)
        self.assertEqual(len(captures.lines), COUNT)
        for values, line in zip(source, captures.lines, strict=True):
            self.assertEqual((line.frame, line.timestamp), (values['frame'], values['timestamp']))
            self.assertEqual(line.latencies, {COLOR_TRACK: values['video_latency'], DEPTH_TRACK: None, CONFIDENCE_TRACK: None})
        readings = read_line_track(chunk, READINGS_TRACK)
        tracklets = read_line_track(chunk, TRACKLETS_TRACK)
        assert readings is not None and tracklets is not None
        self.assertEqual([s.timestamp for s in readings.samples], [v['timestamp'] for v in source])
        self.assertEqual([line_readings(s) is not None for s in readings.samples], [v.get('readings') is not None for v in source])
        self.assertEqual(len(tracklets.samples), len([v for v in source if v.get('tracklets') is not None]))

        captures_played = played(output.parent.parent, output.name)
        self.assertEqual(len(captures_played), COUNT)
        for capture in captures_played:
            kinds = [frame.kind for frame in DEPTH_CAMERA.decode(capture)]
            self.assertEqual(kinds, [FrameType.VIDEO, FrameType.DEPTH])
            self.assertIsNone(capture.latencies[DEPTH_TRACK])
            self.assertIsNotNone(capture.latencies[COLOR_TRACK])
        info = CameraTrackInfo.of(captures_played[0].headers)
        self.assertEqual((info.size, info.depth, info.step_mm), ((320, 240), True, 3))

    def test_an_mp4_chunk_with_its_metadata_beside(self) -> None:
        mp4_of(KEPT, self.recording)
        output = self.convert()
        clip = output / make_track_name(0, COLOR_TRACK, 0, Container.MP4.value)
        names = sorted(p.name for p in output.iterdir())
        self.assertEqual(names, sorted([clip.name, 'in_out.json',
                                        *(make_track_name(0, track, 0, LINE_SUFFIX) for track in (CAPTURES, *LINES))]))
        captures = read_captures(clip)
        assert captures.info is not None
        self.assertEqual([h.name for h in captures.info.pictures], [COLOR_TRACK])
        self.assertEqual(len(captures.lines), COUNT)
        self.assertEqual(set(captures.lines[0].latencies), {COLOR_TRACK})

        captures_played = played(output.parent.parent, output.name)
        self.assertEqual(len(captures_played), COUNT)
        for capture in captures_played:
            self.assertEqual([frame.kind for frame in DEPTH_CAMERA.decode(capture)], [FrameType.VIDEO])
            self.assertIn(READINGS_TRACK, capture.lines)


if __name__ == '__main__':
    unittest.main()
