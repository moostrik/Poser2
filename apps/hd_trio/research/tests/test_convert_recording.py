"""The converter on a small recording of the old layout made with ffmpeg: three cameras of three clips, one tagged at a
wrong rate, with B-frames, and a pose file with the start: the joined video's packets and frames, the estimated
times, the headers' info, the player's read of it, and a second run that skips it."""

import json
import tempfile
import time
import unittest
from pathlib import Path

import h5py

from apps.hd_trio.research.convert_recording import CHUNK_SECONDS, FPS, StartSource, convert, packet_hashes, recording_start, recordings
from modules.camera import COLOR_TRACK
from modules.recording import ChunkFiles, read_captures
from modules.recording.player.recording_folder import RecordingFolder
from modules.video import available, probe, run

FRAMES: dict[int, list[int]] = {0: [12, 11, 5], 1: [12, 12, 4], 2: [11, 12, 6]}     # per camera, per clip
START: float = 1765200000.125


def make_clip(path: Path, frames: int) -> None:
    run(['-y', '-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=30', '-frames:v', str(frames), '-c:v', 'libx264',
         '-bf', '2', '-pix_fmt', 'yuv420p', str(path)], timeout=60)


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = tempfile.TemporaryDirectory()
        root = Path(cls.root.name)
        cls.source = root / 'raw' / '20261206-142012'
        cls.source.mkdir(parents=True)
        for cam_id, counts in FRAMES.items():
            for chunk, frames in enumerate(counts):
                make_clip(cls.source / f'{cam_id}_C_{chunk:03d}.mp4', frames)
        with h5py.File(cls.source / 'pose_000.h5', 'w') as file:
            file.attrs['recording_start'] = START
        cls.output = root / 'work'
        converted = convert(cls.source, cls.output)
        assert converted is not None
        cls.target = converted

    @classmethod
    def tearDownClass(cls) -> None:
        cls.root.cleanup()

    def test_each_camera_keeps_every_packet_of_its_clips_at_23_fps(self) -> None:
        for cam_id, counts in FRAMES.items():
            with self.subTest(cam_id=cam_id):
                video = ChunkFiles(self.target, cam_id, 0).picture(COLOR_TRACK)
                clips = [self.source / f'{cam_id}_C_{chunk:03d}.mp4' for chunk in range(len(counts))]
                self.assertEqual(packet_hashes(video), [h for clip in clips for h in packet_hashes(clip)])
                stream = probe(str(video))
                self.assertEqual((stream.frames, stream.fps), (sum(counts), FPS))

    def test_a_clip_s_frames_spread_over_its_chunk_and_the_last_at_the_full_clips_rate(self) -> None:
        full_rate = sum(sum(counts[:-1]) for counts in FRAMES.values()) / (len(FRAMES) * 2 * CHUNK_SECONDS)
        captures = read_captures(ChunkFiles(self.target, 0, 0))
        times = [line.timestamp for line in captures.lines]
        expected = ([i * CHUNK_SECONDS / 12 for i in range(12)] + [CHUNK_SECONDS + i * CHUNK_SECONDS / 11 for i in range(11)]
                    + [2 * CHUNK_SECONDS + i / full_rate for i in range(5)])
        self.assertEqual([line.frame for line in captures.lines], list(range(28)))
        for got, want in zip(times, expected, strict=True):
            self.assertAlmostEqual(got, want, places=9)
        self.assertTrue(all(line.latencies == {COLOR_TRACK: None} for line in captures.lines))

    def test_the_headers_say_how_the_times_were_made(self) -> None:
        captures = read_captures(ChunkFiles(self.target, 1, 0))
        assert captures.info is not None
        info = captures.info.info
        self.assertEqual((info['start_unix'], info['start_from'], info['source_fps_tag']), (START, 'POSE_H5', 30.0))
        self.assertTrue(info['timing']['estimated'])
        self.assertEqual([chunk['frames'] for chunk in info['cameras']['2']['chunks']], FRAMES[2])
        self.assertEqual(info['cameras']['1']['chunks'][-1]['fps'], None)
        color = captures.info.headers[0]
        self.assertEqual((color.info['width'], color.info['height'], color.info['codec']), (64, 48, 'h264'))
        json.dumps(info, allow_nan=False)

    def test_the_player_finds_the_converted_recording(self) -> None:
        folder = RecordingFolder.find(self.output)[self.target.name]
        found = folder.probe()
        self.assertEqual((found.chunk_frames, list(found.headers)), ([sum(FRAMES[0])], [COLOR_TRACK]))

    def test_a_second_run_skips_it(self) -> None:
        self.assertIsNone(convert(self.source, self.output))
        self.assertEqual(recordings(self.source.parent), [self.source])


class StartTest(unittest.TestCase):
    def test_without_a_pose_file_the_start_is_the_folder_s_name(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / '20261206-142012'
            folder.mkdir()
            self.assertEqual(recording_start(folder), (time.mktime((2026, 12, 6, 14, 20, 12, 0, 0, -1)), StartSource.FOLDER_NAME))
            other = Path(root) / 'take'
            other.mkdir()
            self.assertEqual(recording_start(other), (None, StartSource.UNKNOWN))


if __name__ == '__main__':
    unittest.main()
