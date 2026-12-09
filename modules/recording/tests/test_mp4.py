"""A recording's color `.mp4` through the real encoders, where the iGPU is there: the clip any player plays, at a
constant rate, with the other tracks beside it in files of their own; played back at its recorded times. And a version 1
recording, such clips without the rest."""

import subprocess
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from modules import video
from modules.camera import (COLOR_TRACK, IMU_TRACK, SENSOR_TRACK, TRACKLETS_TRACK, CameraFrame,
                            CameraTracklets, CameraTrackInfo, FrameType, TiltCorrection, replay, straight_image)
from modules.recording import Capture, read_captures, read_line_samples
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, IGPU_RECORDS, TRACKLETS, FPS, Played, cam_frame, cam_tracklets, collect, \
    depth_frame, files, headers, player, record

COUNT: int = 30


def feed(rec) -> None:
    for i in range(COUNT):
        t: float = 100.0 + i / FPS
        rec.submit(DEPTH_CAMERA, cam_frame(0, i * 8 % 250, t))
        rec.submit(DEPTH_CAMERA, depth_frame(1000, t, size=(160, 120)))
        rec.submit(TRACKLETS, cam_tracklets(0, t))
        time.sleep(0.003)


def color_and_tracklets(rec) -> None:
    for i in range(COUNT):
        t: float = 100.0 + i / FPS
        rec.submit(CAMERA, cam_frame(0, i * 8 % 250, t))
        rec.submit(TRACKLETS, cam_tracklets(0, t))
        time.sleep(0.003)


def probe(path: Path, entry: str) -> str:
    """One entry of the clip's first video stream, as ffprobe writes it."""
    args = ['-select_streams', 'v:0', '-show_entries', f'stream={entry}', '-of', 'csv=p=0', str(path)]
    out, _ = video.popen(args, subprocess.DEVNULL, subprocess.PIPE, command=video.FFPROBE).communicate(timeout=20)
    return out.decode().strip()


def replay_settings() -> replay.ReplayCameraSettings:
    settings = replay.ReplayCameraSettings()
    settings.initialize()
    return settings


def replayed(play, camera: replay.Camera, count: int) -> list[CameraFrame]:
    """The frames the replay camera sends while its player plays, until `count` came."""
    frames: list[CameraFrame] = []
    camera.add_frame_callback(frames.append)
    camera.start()
    play.start()
    try:
        deadline = time.perf_counter() + 10.0
        while len(frames) < count and time.perf_counter() < deadline:
            time.sleep(0.01)
    finally:
        play.settings.stop = True
        play.stop()
        camera.stop()
        camera.join()
    return frames


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
class Mp4Test(unittest.TestCase):
    def test_the_color_is_a_clip_with_the_other_tracks_beside(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [DEPTH_CAMERA, TRACKLETS], 1, feed)
            names = sorted(p.name for p in recording.iterdir())
            chunk = files(recording)
            clip = chunk.picture(COLOR_TRACK)
            codec, rate, average, frames = (probe(clip, entry) for entry in ('codec_name', 'r_frame_rate', 'avg_frame_rate', 'nb_frames'))
            captures = read_captures(chunk)
            tracklets = read_line_samples(chunk, TRACKLETS_TRACK)
        self.assertEqual(names, ['0_captures_000.csv', '0_color_000.mp4', '0_confidence_000.mp4', '0_depth_000.mp4',
                                 '0_headers_000.json', '0_imu_000.csv', '0_sensor_000.csv', '0_tracklets_000.csv'])
        self.assertEqual((codec, rate, average, frames), ('h264', '60/1', '60/1', str(COUNT)))   # constant: any player plays it at fps
        assert captures.info is not None and tracklets is not None
        self.assertEqual([h.name for h in captures.info.pictures], [COLOR_TRACK, 'depth', 'confidence'])
        self.assertEqual(len(captures.lines), COUNT)
        self.assertAlmostEqual(captures.lines[5].timestamp, 100.0 + 5 / FPS)
        self.assertEqual(set(captures.lines[5].latencies), {COLOR_TRACK, IMU_TRACK, SENSOR_TRACK, 'depth', 'confidence', TRACKLETS_TRACK})
        self.assertEqual(tracklets[5].timestamp, captures.lines[5].timestamp)
        self.assertEqual(len(tracklets[5].rows), 1)

    def test_a_color_clip_plays_at_its_recorded_times_with_its_lines(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA, TRACKLETS], 1, color_and_tracklets)
            play = player(root, 1, headers([CAMERA, TRACKLETS]))
            play.settings.folder = recording.name
            played: list[Played] = []
            collect(play, played, CAMERA)
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while len(played) < COUNT and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()
        first = played[:COUNT]
        self.assertEqual(len(first), COUNT)
        self.assertTrue(all(p[1] == FrameType.VIDEO for p in first))
        self.assertEqual([p[3] for p in first], [100.0 + i / FPS for i in range(COUNT)])
        capture: Capture = first[3][5]
        self.assertEqual(capture.lines[TRACKLETS_TRACK].timestamp, first[3][3])
        self.assertAlmostEqual(capture.latencies[COLOR_TRACK] or 0.0, 0.01)
        captures = np.array([p[4] for p in first[5:]], dtype=np.float64)       # on the play's clock, 1/60 s apart
        np.testing.assert_allclose(np.diff(captures), 1.0 / FPS, atol=1e-6)

    def test_the_mirror_comes_back_with_the_app_s_rotation(self) -> None:
        """Mirrored frames, as smile's camera delivers them, are stored as delivered and play out of the replay camera
        mirrored and turned by the app's rotation: smile's transpose."""
        def turned(rec) -> None:
            for i in range(COUNT):
                rec.submit(CAMERA, replace(cam_frame(0, 100, 100.0 + i / FPS), mirror=True))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA], 1, turned)
            info = read_captures(files(recording)).info
            assert info is not None
            track_info = CameraTrackInfo.of({h.name: h for h in info.pictures})
            self.assertEqual(track_info.size, (320, 240))     # as delivered
            self.assertTrue(track_info.mirror)

            play = player(root, 1, CAMERA.headers)
            play.settings.folder = recording.name
            settings = replay_settings()
            frames = replayed(play, replay.Camera(play, CAMERA, None, settings, settings.sensor, settings.imu, rotation=90), 5)
        self.assertGreaterEqual(len(frames), 5)
        for frame in frames:
            self.assertEqual(frame.image.shape[:2], (240, 320))
            self.assertTrue(frame.mirror)
            np.testing.assert_array_equal(straight_image(frame), frame.image.transpose(1, 0, 2))

    def test_a_version_1_recording_plays(self) -> None:
        """Color clips without lines, `<cam>_C_<chunk>.mp4`, as every old hd_trio and white_space recording is: found,
        color only, its frames as stored, with no mirror, no reprojection, no tilt, no sensor reading and no lens."""
        def mirrored(rec) -> None:
            for i in range(COUNT):
                rec.submit(CAMERA, replace(cam_frame(0, 40 + i * 5, 100.0 + i / FPS), mirror=True))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA], 1, mirrored)
            clip = files(recording).picture(COLOR_TRACK)
            for path in recording.iterdir():
                if path != clip:
                    path.unlink()
            clip.rename(recording / '0_C_000.mp4')
            found = RecordingFolder.find(root / 'recordings')
            held = found[recording.name].probe()

            play = player(root, 1, headers([CAMERA, TRACKLETS]))
            play.settings.folder = recording.name
            settings = replay_settings()
            camera = replay.Camera(play, CAMERA, TRACKLETS, settings, settings.sensor, settings.imu,
                                   tilt_correction=TiltCorrection(True), rotation=90)
            messages: list[CameraTracklets] = []
            camera.add_tracklet_callback(messages.append)
            frames = replayed(play, camera, COUNT)

        self.assertEqual((held.chunk_frames, held.headers), ([COUNT], {}))
        self.assertGreaterEqual(len(frames), COUNT)
        self.assertEqual(messages, [])
        for i, frame in enumerate(frames[:COUNT]):
            self.assertEqual((frame.kind, frame.image.shape[:2]), (FrameType.VIDEO, (240, 320)))
            self.assertLess(abs(float(np.median(frame.image)) - (40 + i * 5)), 4.0)
            self.assertFalse(frame.mirror)
            self.assertIsNone(frame.reprojection)
            self.assertEqual((frame.imu, frame.sensor), (None, None))
            self.assertIsNone(frame.intrinsics)


if __name__ == '__main__':
    unittest.main()
