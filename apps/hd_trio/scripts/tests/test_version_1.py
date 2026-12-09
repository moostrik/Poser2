"""The version 1 reader (`apps/hd_trio/scripts/version_1.py`) on a small recording of that layout made with ffmpeg:
three cameras of three clips with B-frames, tagged at another rate, and a pose file with the start. A research
recording keeps every packet at 23 fps with estimated times and says how in its headers; one stamped at a rate has its
video and capture times at i / fps; each frame has an empty `imu` and `sensor` row; the player finds it."""

import json
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path

import h5py

from apps.hd_trio.scripts.version_1 import CHUNK_SECONDS, FPS, StartSource, convert, find_clips, recording_start
from modules.camera import COLOR_TRACK, IMU_TRACK, SENSOR_TRACK, line_imu, line_sensor
from modules.recording import ChunkFiles, read_captures, read_line_samples, read_stream, write_folder
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.tests.test_converter import make_clip
from modules.video import available

FRAMES: dict[int, list[int]] = {0: [12, 11, 5], 1: [12, 12, 4], 2: [11, 12, 6]}     # per camera, per clip
START: float = 1765200000.125


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.root.name)
        cls.source = root / 'raw' / '20261206-142012'
        cls.source.mkdir(parents=True)
        for cam_id, counts in FRAMES.items():
            for chunk, frames in enumerate(counts):
                make_clip(cls.source / f'{cam_id}_C_{chunk:03d}.mp4', frames)
        with h5py.File(cls.source / 'pose_000.h5', 'w') as file:
            file.attrs['recording_start'] = START
        (cls.source / 'in_out.json').write_text('{"in": 0.0, "out": 1.0}', encoding='utf-8')
        cls.output = root / 'work'
        cls.target = write_folder(cls.output / cls.source.name, lambda part: convert(cls.source, part))
        cls.stamped = write_folder(root / 'stamped' / cls.source.name, lambda part: convert(cls.source, part, 30.0))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.root.cleanup()

    def clips(self, cam_id: int) -> list[Path]:
        return [self.source / f'{cam_id}_C_{chunk:03d}.mp4' for chunk in range(len(FRAMES[cam_id]))]

    def test_each_camera_keeps_every_packet_of_its_clips_at_23_fps(self) -> None:
        for cam_id, counts in FRAMES.items():
            with self.subTest(cam_id=cam_id):
                video = read_stream(ChunkFiles(self.target, cam_id, 0).picture(COLOR_TRACK)).packets
                self.assertEqual([p.data for p in video], [p.data for clip in self.clips(cam_id) for p in read_stream(clip).packets])
                self.assertEqual(sorted(p.pts for p in video), [i * Fraction(1, 23) for i in range(sum(counts))])

    def test_a_clip_s_frames_spread_over_its_chunk_and_the_last_at_the_full_clips_rate(self) -> None:
        full_rate = sum(sum(counts[:-1]) for counts in FRAMES.values()) / (len(FRAMES) * 2 * CHUNK_SECONDS)
        captures = read_captures(ChunkFiles(self.target, 0, 0))
        times = [line.timestamp for line in captures.lines]
        expected = ([i * CHUNK_SECONDS / 12 for i in range(12)] + [CHUNK_SECONDS + i * CHUNK_SECONDS / 11 for i in range(11)]
                    + [2 * CHUNK_SECONDS + i / full_rate for i in range(5)])
        self.assertEqual([line.frame for line in captures.lines], list(range(28)))
        for got, want in zip(times, expected, strict=True):
            self.assertAlmostEqual(got, want, places=9)
        self.assertTrue(all(line.latencies == {COLOR_TRACK: None, IMU_TRACK: None, SENSOR_TRACK: None} for line in captures.lines))

    def test_each_frame_has_an_empty_imu_and_sensor_row(self) -> None:
        files = ChunkFiles(self.target, 2, 0)
        for track, read in ((IMU_TRACK, line_imu), (SENSOR_TRACK, line_sensor)):
            samples = read_line_samples(files, track)
            assert samples is not None
            self.assertEqual(len(samples), sum(FRAMES[2]))
            self.assertTrue(all(len(s.rows) == 1 and read(s) is None for s in samples))

    def test_the_headers_say_how_the_times_were_made(self) -> None:
        captures = read_captures(ChunkFiles(self.target, 1, 0))
        assert captures.info is not None
        info = captures.info.info
        self.assertEqual((info['start_unix'], info['start_from'], info['source_fps_tag'], info['video_fps']), (START, 'POSE_H5', 30.0, FPS))
        self.assertTrue(info['timing']['estimated'])
        self.assertEqual([chunk['frames'] for chunk in info['cameras']['2']['chunks']], FRAMES[2])
        self.assertEqual(info['cameras']['1']['chunks'][-1]['fps'], None)
        color = captures.info.headers[0]
        self.assertEqual((color.info['width'], color.info['height'], color.info['codec']), (64, 48, 'h264'))
        json.dumps(info, allow_nan=False)
        self.assertEqual((self.target / 'in_out.json').read_text(encoding='utf-8'), '{"in": 0.0, "out": 1.0}')

    def test_stamped_at_a_rate_the_video_and_the_captures_are_at_i_over_fps(self) -> None:
        files = ChunkFiles(self.stamped, 0, 0)
        frames = sum(FRAMES[0])
        self.assertEqual(sorted(p.pts for p in read_stream(files.picture(COLOR_TRACK)).packets), [i * Fraction(1, 30) for i in range(frames)])
        captures = read_captures(files)
        self.assertEqual([line.timestamp for line in captures.lines], [i / 30 for i in range(frames)])
        assert captures.info is not None
        self.assertFalse(captures.info.info['timing']['estimated'])

    def test_the_player_finds_the_converted_recording(self) -> None:
        folder = RecordingFolder.find(self.output)[self.target.name]
        found = folder.probe()
        self.assertEqual((found.chunk_frames, list(found.headers)), ([sum(FRAMES[0])], [COLOR_TRACK, IMU_TRACK, SENSOR_TRACK]))

    def test_its_clips_are_found_by_camera_and_chunk(self) -> None:
        self.assertEqual({cam_id: sorted(chunks) for cam_id, chunks in find_clips(self.source).items()}, {0: [0, 1, 2], 1: [0, 1, 2], 2: [0, 1, 2]})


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
