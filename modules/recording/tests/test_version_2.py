"""A version 2 chunk kept as a file, `version_2/0_000.mkv`: every later version reads it as it was recorded. Its ten
frames tell their number in every track; it is never recorded anew."""

import shutil
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from modules import video
from modules.camera import CameraFrame, CameraTracklets, DepthAlignment, FrameReadings, FrameType
from modules.recording import Track, read_metadata, replay
from modules.recording.chunk import ChunkInfo, tags_info
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.tests.recordings import BOX, FPS, LENS, POINTS, cam_tracklets, player, stream_frames
from modules.utils import Rect

KEPT: Path = Path(__file__).parent / 'version_2' / '0_000.mkv'
COUNT: int = 10
ALIGNMENT: DepthAlignment = DepthAlignment([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]], LENS, (320, 240),
                                           [[1.0, 0.0, 0.0, -0.0376], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
INFO: ChunkInfo = ChunkInfo(320, 240, LENS, True, FPS, ALIGNMENT, depth=True, confidence=True, tracklets=True, poses=True,
                            straightened=False, depth_step_mm=3)


@unittest.skipUnless(video.available(), 'no ffmpeg')
class Version2Test(unittest.TestCase):
    def test_its_info_line_and_its_tags_read_back(self) -> None:
        self.assertEqual(read_metadata(KEPT).info, INFO)
        tags = video.probe(str(KEPT)).tags
        self.assertEqual(tags['version'], '2')
        self.assertEqual(tags_info(tags), INFO)

    def test_every_track_holds_its_frames(self) -> None:
        for track in (Track.VIDEO, Track.DEPTH, Track.CONFIDENCE):
            self.assertEqual(stream_frames(KEPT, int(track)), COUNT)
        frames = read_metadata(KEPT).frames
        self.assertEqual(len(frames), COUNT)
        for i, frame in enumerate(frames):
            self.assertAlmostEqual(frame.timestamp, 100.0 + i / FPS)
            self.assertEqual(frame.readings, FrameReadings(-30.0 + i, 1.0, 1000, 100))
            self.assertAlmostEqual(frame.video_latency or 0.0, 0.01)
            self.assertAlmostEqual(frame.tracklet_latency or 0.0, 0.033)
            self.assertAlmostEqual(frame.pose_latency or 0.0, 0.05)
            assert frame.tracklets is not None and frame.poses is not None
            self.assertEqual(frame.tracklets, cam_tracklets(0, frame.timestamp).tracklets)
            box, points = frame.poses[3]
            np.testing.assert_allclose(Rect(*(float(v) for v in box)).x, BOX.x, atol=1e-5)
            np.testing.assert_allclose(points, POINTS, atol=1e-5)

    @unittest.skipUnless(video.encoder_works(video.Hardware.iGPU), 'no iGPU decoder')
    def test_it_plays(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'recordings' / 'kept').mkdir(parents=True)
            shutil.copy(KEPT, root / 'recordings' / 'kept')
            held = RecordingFolder.find(root / 'recordings')['kept'].probe('.mp4')
            play = player(root, 1)
            play.settings.folder = 'kept'
            settings = replay.ReplayCameraSettings()
            settings.initialize()
            camera = replay.Camera(play, settings, settings.sensor, settings.imu)
            frames: list[CameraFrame] = []
            messages: list[CameraTracklets] = []
            camera.add_frame_callback(frames.append)
            camera.add_tracklet_callback(messages.append)
            camera.start()
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while (len(frames) < 2 * COUNT or len(messages) < COUNT) and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()
                camera.stop()
                camera.join()

        self.assertEqual((held.chunk_frames, held.tracks), ([COUNT], set(Track) - {Track.PLAYERS}))     # kept before the players
        colors = [f for f in frames if f.kind == FrameType.VIDEO][:COUNT]
        depths = [f for f in frames if f.kind == FrameType.DEPTH][:COUNT]
        self.assertEqual((len(colors), len(depths)), (COUNT, COUNT))
        self.assertTrue(all(f.mirror and f.intrinsics == LENS for f in colors))
        for i, (color, depth) in enumerate(zip(colors, depths)):
            self.assertLess(abs(float(np.median(color.image)) - (20 + i * 20)), 6.0)
            self.assertLess(abs(float(np.median(depth.image)) - (1500 + i * 300)), 40)
            assert depth.confidence is not None
            self.assertLess(abs(float(np.median(depth.confidence)) - (50 + i * 20)), 6.0)
            self.assertEqual(depth.alignment, ALIGNMENT)
        self.assertGreaterEqual(len(messages), COUNT)
        self.assertTrue(all(m.straightened for m in messages))


if __name__ == '__main__':
    unittest.main()
