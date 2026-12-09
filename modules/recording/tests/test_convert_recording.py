"""The converter (`scripts/convert_recording.py`) on the kept version 3 chunks, an `.mkv` of color, depth, confidence
and masks with its readings, tracklets, players, poses and mask slots attached, and an `.mp4` color clip with its lines
beside: the source kept as it was, a file per track, each picture's packets the same, and played by the player through
the producers' codecs as recorded, a track that never came or did not run included."""

import shutil
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from modules import video
from modules.camera import (COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, MASK_SLOTS_TRACK, MASKS_TRACK, PLAYERS_TRACK,
                            READINGS_TRACK, TRACKLETS_TRACK, CameraMasks, CameraPoses, CameraTracklets, FrameReadings, FrameType,
                            MasksTrackCodec, TrackletTrackCodec, recorded_readings)
from modules.perception import POSES_TRACK
from modules.recording import Capture, TrackCodec
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, POSES, headers, player

from scripts.convert_recording import convert, stream_hashes

KEPT: Path = Path(__file__).parent / 'version_3'        # made by the version 3 recorder
COUNT: int = 10
TRACKLETS: TrackletTrackCodec = TrackletTrackCodec(players=True)
MASKS: MasksTrackCodec = MasksTrackCodec(3)


def played(root: Path, folder: str, codecs: list[TrackCodec]) -> list[Capture]:
    """The first captures of `root`'s recording `folder` the player hands over, of `codecs`' tracks."""
    play = player(root, 1, headers(codecs))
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


@unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
class ConvertTest(unittest.TestCase):
    """Each kept chunk was fed frames 0 to 9: tracklets with nobody in frame 4; players none in frames 0, 6 and 9, and
    nobody in frame 3; no poses in frame 5, nobody in frame 6; no mask in frame 2, no slot in frame 7."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root: Path = Path(folder.name)
        self.recording: Path = self.root / 'recordings' / 'take'

    def convert(self, kept: str) -> Path:
        """The kept chunk converted, its source kept as it was and never converted over a folder that is there; the
        converted folder, beside the source in the recordings for the player, which leaves the source out."""
        shutil.copytree(KEPT / kept, self.recording)
        (self.recording / 'in_out.json').write_text('{"in": 0.0, "out": 1.0}', encoding='utf-8')
        before = {p.name: p.read_bytes() for p in self.recording.iterdir()}
        results = convert(self.recording)
        self.assertEqual({p.name: p.read_bytes() for p in self.recording.iterdir()}, before)
        self.assertTrue(results and all(result.same for result in results), results)
        with self.assertRaises(FileExistsError):
            convert(self.recording)
        output = self.recording.with_name('take_v2')
        self.assertEqual((output / 'in_out.json').read_bytes(), before['in_out.json'])
        with self.assertLogs('modules.recording.player.recording_folder', 'WARNING'):
            self.assertEqual(list(RecordingFolder.find(self.root / 'recordings')), [output.name])
        return output

    def check_lines(self, captures: list[Capture]) -> None:
        """The readings, tracklets, players and poses of frames 0 to 9 as fed."""
        self.assertEqual([c.source_frame.number for c in captures], list(range(COUNT)))
        for i, capture in enumerate(captures):
            self.assertEqual(recorded_readings(capture), FrameReadings(0.0, 1.0, 1000, 100))
            [tracklets] = TRACKLETS.decode(capture)
            assert isinstance(tracklets, CameraTracklets)
            self.assertEqual(len(tracklets.tracklets), 0 if i == 4 else 1)
            if i != 4:
                self.assertEqual(tracklets.tracklets[0].roi.x, 0.1)
            if i in (0, 6, 9):
                self.assertNotIn(PLAYERS_TRACK, capture.lines)
                self.assertIsNone(tracklets.players)
            else:
                assert tracklets.players is not None
                self.assertEqual(len(tracklets.players), 0 if i == 3 else 1)
                if i != 3:
                    self.assertEqual(tracklets.players[0].device_age, i)
                    self.assertAlmostEqual(tracklets.players[0].created_at - tracklets.players[0].timestamp, 100.0 - (100.0 + i / 60.0))
            self.assertAlmostEqual(capture.lines[TRACKLETS_TRACK].latency or 0.0, 0.03)
            poses = POSES.decode(capture)
            if i == 5:
                self.assertEqual(poses, [])
            else:
                [found] = poses
                assert isinstance(found, CameraPoses)
                self.assertEqual([pose.track_id for pose in found.poses], [] if i == 6 else [3])

    def test_an_mkv_chunk(self) -> None:
        output = self.convert('mkv')
        self.assertEqual(sorted(p.name for p in output.iterdir()),
                         sorted(['in_out.json', '0_headers_000.json', '0_captures_000.csv',
                                 *(f'0_{track}_000.mp4' for track in (COLOR_TRACK, DEPTH_TRACK, CONFIDENCE_TRACK, MASKS_TRACK)),
                                 *(f'0_{track}_000.csv' for track in (READINGS_TRACK, TRACKLETS_TRACK, PLAYERS_TRACK, POSES_TRACK,
                                                                      MASK_SLOTS_TRACK))]))
        captures = played(self.root, output.name, [DEPTH_CAMERA, TRACKLETS, POSES, MASKS])
        self.check_lines(captures)
        for i, capture in enumerate(captures):
            frames = DEPTH_CAMERA.decode(capture)
            self.assertEqual([frame.kind for frame in frames], [FrameType.VIDEO, FrameType.DEPTH])
            self.assertLess(abs(float(np.median(frames[1].image)) - (1000 + i * 30)), 20.0)     # lossy, as recorded
            [masks] = MASKS.decode(capture)
            assert isinstance(masks, CameraMasks)
            self.assertEqual(masks.image is None, i == 2)
            self.assertEqual(masks.slots, frozenset() if i == 7 else frozenset({0}))

    def test_an_mp4_chunk_with_its_lines_beside(self) -> None:
        output = self.convert('mp4')
        self.assertEqual(sorted(p.name for p in output.iterdir()),
                         sorted(['in_out.json', '0_headers_000.json', '0_captures_000.csv', '0_color_000.mp4',
                                 *(f'0_{track}_000.csv' for track in (READINGS_TRACK, TRACKLETS_TRACK, PLAYERS_TRACK, POSES_TRACK))]))
        captures = played(self.root, output.name, [CAMERA, TRACKLETS, POSES])
        self.check_lines(captures)
        for capture in captures:
            self.assertEqual([frame.kind for frame in CAMERA.decode(capture)], [FrameType.VIDEO])


class StreamHashesTest(unittest.TestCase):
    """ffmpeg's `-f streamhash` output read in both layouts, as sample text."""

    def test_the_layout_with_header_lines(self) -> None:
        text = ('#format: stream checksums\n#version: 2\n#hash: MD5\n'
                '#extradata 0,                              45, 6b93ee67e58c4b744cc7157bede4f139\n'
                '#tb 0: 1/1000\n#stream#, size, hash\n'
                '0,        1618, adf5b3fb6d1bc545ff5c1e8821b297bc, S=1,       40, edb22f15f117e6980b1263ae9d08c807\n')
        self.assertEqual(stream_hashes(text), ['1618,adf5b3fb6d1bc545ff5c1e8821b297bc'])

    def test_the_layout_before(self) -> None:
        text = '0,v,MD5=adf5b3fb6d1bc545ff5c1e8821b297bc\n\n'
        self.assertEqual(stream_hashes(text), ['v,MD5=adf5b3fb6d1bc545ff5c1e8821b297bc'])


if __name__ == '__main__':
    unittest.main()
