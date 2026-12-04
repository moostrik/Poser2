"""One camera recorded and played back through the real encoders, the merge and the player, where the
iGPU is there: a split, the recorded time, color only, two recordings, a chunk's tracks, the straight image's
tracklets and flag, the players a camera held, the depth's unit, captures dropped for the bound."""

import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import CameraFrame, CameraTracklets, ClipFrame, Tracklet, TrackingStatus, ClipInfo, FrameReadings, FrameType, \
    TiltCorrection
from modules.recording import Container, Track, Player, PlayerSettings, Recorder, ChunkSettings, read_metadata, replay
from modules.recording.chunk import ChunkInfo, info_values, make_chunk_name, make_file_name, parse_metadata
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.recorder import RecState
from modules.recording.tests.recordings import LENS, video_frame, poses, depth_frame, recorder, stream_frames, stream_images, stream_packets, \
    cam_frame, cam_tracklets, record, player, Played, clip_metadata, collect, FPS


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class RoundTripTest(unittest.TestCase):
    def test_a_split_keeps_the_streams_in_step_across_chunks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            rec = recorder([Track.VIDEO, Track.DEPTH], str(root / 'temp'), 'recordings', str(root), chunks=True)
            assert rec.chunk_settings is not None
            rec.start()
            rec.settings.start = True
            deadline = time.perf_counter() + 10.0
            while rec._get_state() != RecState.REC and time.perf_counter() < deadline:
                time.sleep(0.01)
            time.sleep(0.1)
            for i in range(30):
                rec.submit_frame(video_frame(i))
                rec.submit_frame(depth_frame(1000 + i * 30, float(i), 100 + i * 3))
                time.sleep(0.002)
            ChunkSettings.split.fire(rec.chunk_settings)
            while rec.split_requested.is_set() and time.perf_counter() < deadline:
                time.sleep(0.01)
            time.sleep(0.2)
            for i in range(30, 50):
                rec.submit_frame(video_frame(i))
                rec.submit_frame(depth_frame(1000 + i * 30, float(i), 100 + i * 3))
                time.sleep(0.002)
            rec.settings.stop = True
            while rec._get_state() != RecState.IDLE and time.perf_counter() < deadline + 10.0:
                time.sleep(0.01)
            rec.stop()

            recording = next((root / 'recordings').iterdir())
            self.assertEqual(sorted(p.name for p in recording.iterdir()), [make_chunk_name(0, 0), make_chunk_name(0, 1)])
            for chunk, count, first in ((0, 30, 0), (1, 20, 30)):
                path = recording / make_chunk_name(0, chunk)
                self.assertEqual(stream_frames(path, 0), count)
                self.assertEqual(stream_frames(path, 1), count)
                self.assertEqual(stream_frames(path, 2), count)
                metadata = read_metadata(path)
                self.assertEqual(len(metadata.frames), count)
                assert metadata.info is not None
                self.assertTrue(metadata.info.confidence)
                confidences = stream_images(path, 2)
                self.assertEqual(len(confidences), count)
                for i, image in enumerate(confidences):       # back within a few levels
                    self.assertLess(abs(float(np.median(image)) - (100 + (first + i) * 3)), 4.0)
            readings = read_metadata(recording / make_chunk_name(0, 1)).frames[0].readings
            assert readings is not None
            self.assertEqual(readings.tilt, 0.0)     # frame 30 opens chunk 1
            self.assertEqual(list((root / 'temp').rglob('*.*')), [])

    def test_a_recording_plays_back_in_step(self) -> None:
        count = 40
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:   # a stopped decoder holds its file for a moment
            root = Path(folder)
            rec = recorder([Track.VIDEO, Track.DEPTH], str(root / 'temp'), 'recordings', str(root))
            rec.start()
            rec.settings.start = True
            deadline = time.perf_counter() + 5.0
            while rec._get_state() != RecState.REC and time.perf_counter() < deadline:
                time.sleep(0.01)
            for i in range(count):
                rec.submit_frame(video_frame(i, i / 60.0))
                rec.submit_frame(depth_frame(1000 + i * 30, i / 60.0))
                time.sleep(0.002)
            rec.settings.stop = True
            while rec._get_state() != RecState.IDLE and time.perf_counter() < deadline + 10.0:
                time.sleep(0.01)
            rec.stop()

            chunks = list((root / 'recordings').glob('*/' + make_chunk_name(0, 0)))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(sorted(p.name for p in chunks[0].parent.iterdir()), [make_chunk_name(0, 0)])
            self.assertEqual(video.probe(str(chunks[0])).frames, count)
            metadata = read_metadata(chunks[0])
            self.assertEqual(metadata.info, ChunkInfo(896, 720, LENS, False, 60.0, confidence=True, straightened=False))
            self.assertEqual(metadata.frames[3].readings, FrameReadings(-27.0, 1.0, 1000, 100))
            self.assertAlmostEqual(metadata.frames[3].video_latency or 0.0, 0.01)

            settings = PlayerSettings()
            settings.video_decoder = video.Hardware.iGPU
            settings.video_path = 'recordings'
            settings.fps = 120.0
            settings.folder = chunks[0].parent.name
            player = Player(settings, 1, list(Track), str(root))
            played: list[tuple[FrameType, int, FrameReadings | None]] = []
            moments: list[tuple[float, float | None]] = []      # when each color frame came, and its capture on the play's clock
            player.add_frame_callback(lambda clip: played.append((clip.kind, int(np.median(clip.image)),
                                                                  metadata.readings if (metadata := clip_metadata(clip)) else None)))
            player.add_frame_callback(lambda clip: moments.append((time.perf_counter(), clip.timestamp)) if clip.kind == FrameType.VIDEO else None)
            player.start()
            deadline = time.perf_counter() + 10.0
            while len(played) < 2 * count and time.perf_counter() < deadline:
                time.sleep(0.01)
            player.settings.stop = True
            player.stop()

        depths = [entry for entry in played if entry[0] == FrameType.DEPTH]
        colors = [entry for entry in played if entry[0] == FrameType.VIDEO]
        self.assertGreaterEqual(len(depths), count)
        self.assertEqual(len(depths), len(colors))
        for i in range(count):
            self.assertLess(abs(depths[i][1] - (1000 + i * 30)), 40)
            self.assertEqual(depths[i][2], FrameReadings(-30.0 + i, 1.0, 1000, 100))
        # On the recorded time: 1/60 s apart as recorded, not 1/120 as `fps` says, each at its capture
        captures = [captured for _, captured in moments[:count]]
        assert all(c is not None for c in captures)
        steps = np.diff(np.array(captures, dtype=np.float64))
        np.testing.assert_allclose(steps, 1.0 / 60.0, atol=1e-6)
        lags = [came - captured for came, captured in moments[:count] if captured is not None]
        self.assertGreaterEqual(min(lags), 0.0)
        self.assertLess(float(np.median(lags)), 0.015)

    def test_a_color_only_recording_is_one_chunk_with_its_metadata(self) -> None:
        count = 20
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            rec = recorder([Track.VIDEO], str(root / 'temp'), 'recordings', str(root))
            rec.start()
            rec.settings.start = True
            deadline = time.perf_counter() + 5.0
            while rec._get_state() != RecState.REC and time.perf_counter() < deadline:
                time.sleep(0.01)
            for i in range(count):
                rec.submit_frame(video_frame(i))
                time.sleep(0.002)
            rec.settings.stop = True
            while rec._get_state() != RecState.IDLE and time.perf_counter() < deadline + 10.0:
                time.sleep(0.01)
            rec.stop()

            chunks = list((root / 'recordings').glob('*/' + make_chunk_name(0, 0)))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(stream_frames(chunks[0], 0), count)
            metadata = read_metadata(chunks[0])
            self.assertEqual(metadata.info, ChunkInfo(896, 720, LENS, False, 60.0, None, False, straightened=False))
            self.assertEqual(len(metadata.frames), count)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class ConfidencePlaybackTest(unittest.TestCase):
    def test_the_confidence_plays_back_on_its_depth_and_a_seek_finds_all_three_whole(self) -> None:
        """Keyframes apart as the settings files record them: a seek goes to a color keyframe, so the depth and its
        confidence need theirs there. Each stream tells the frame: the depth 1000 + 30 per frame, the confidence
        50 + 2 per frame."""
        count: int = 90
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            rec = recorder([Track.VIDEO, Track.DEPTH], str(root / 'temp'), 'recordings', str(root), keyframe_interval=30)
            rec.start()
            rec.settings.start = True
            deadline = time.perf_counter() + 10.0
            while rec._get_state() != RecState.REC and time.perf_counter() < deadline:
                time.sleep(0.01)
            for i in range(count):
                rec.submit_frame(video_frame(i, i / 30.0))
                rec.submit_frame(depth_frame(1000 + i * 30, i / 30.0, 50 + i * 2))
                time.sleep(0.002)
            rec.settings.stop = True
            while rec._get_state() != RecState.IDLE and time.perf_counter() < deadline + 10.0:
                time.sleep(0.01)
            rec.stop()

            chunk = next((root / 'recordings').glob('*/' + make_chunk_name(0, 0)))
            keyframes = [sorted(pts for pts, key in stream_packets(chunk, s) if key) for s in (0, 1, 2)]
            self.assertEqual(keyframes[2], keyframes[0])
            self.assertEqual(keyframes[1], keyframes[0])

            settings = PlayerSettings()
            settings.video_decoder = video.Hardware.iGPU
            settings.video_path = 'recordings'
            settings.fps = 30.0
            settings.folder = chunk.parent.name
            play = Player(settings, 1, list(Track), str(root))
            depths: list[tuple[int, float | None]] = []      # each depth's frame, and its confidence's median
            play.add_frame_callback(lambda clip: depths.append(
                (round((int(np.median(clip.image)) - 1000) / 30), float(np.median(clip.confidence)) if clip.confidence is not None else None))
                if clip.kind == FrameType.DEPTH else None)
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while len(depths) < 5 and time.perf_counter() < deadline:
                    time.sleep(0.01)
                arrived: int = len(depths)
                play.settings.seek = 50 / count
                play.settings.seek = -1.0
                while not [d for d in depths[arrived:] if d[0] >= 55] and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()

        self.assertTrue(all(c is not None for _, c in depths))
        after: list[tuple[int, float | None]] = depths[arrived:]
        frames: list[int] = [f for f, _ in after]
        self.assertIn(50, frames)
        for f, c in after[frames.index(50):]:
            assert c is not None
            self.assertLess(abs(c - (50 + f * 2)), 4.0, f'frame {f}')


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class HevcChunkTest(unittest.TestCase):
    def test_an_hevc_chunk_keeps_its_rate_and_frames(self) -> None:
        """The color part is an mkv whatever the codec: a raw .hevc has no timestamps, and the merge refuses it."""
        count: int = 30

        def color(rec: Recorder) -> None:
            for i in range(count):
                rec.submit_frame(cam_frame(0, 60 + i * 4, 100.0 + i / FPS))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [Track.VIDEO], 1, color, codec=video.ClipCodec.HEVC)
            chunk = recording / make_chunk_name(0, 0)
            self.assertTrue(chunk.is_file())
            info = video.probe(str(chunk))
            self.assertEqual(info.frames, count)
            self.assertAlmostEqual(info.fps, FPS)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class TwoRecordingsTest(unittest.TestCase):
    def test_the_second_recording_takes_nothing_of_the_first(self) -> None:
        def with_poses(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit_frame(cam_frame(0, 40, t))
                rec.submit_frame(depth_frame(3000, t, size=(160, 120)))
                rec.submit_poses(poses(t), {0: t}, t + 0.05)
                time.sleep(0.003)

        def color_only(rec: Recorder) -> None:
            for i in range(20):
                rec.submit_frame(cam_frame(0, 200, 500.0 + i / FPS))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            first = record(root, [Track.VIDEO, Track.DEPTH], 1, with_poses)
            second = record(root, [Track.VIDEO], 1, color_only, 'second')
            play = player(root, 1)
            play.settings.folder = first.name
            played: list[Played] = []
            collect(play, played)
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while len(played) < 20 and time.perf_counter() < deadline:
                    time.sleep(0.01)
                play.settings.folder = second.name
                while not [p for p in played if p[1] == FrameType.VIDEO and p[2] > 150] and time.perf_counter() < deadline:
                    time.sleep(0.01)
                switched = len(played)
                time.sleep(0.4)
            finally:
                play.settings.stop = True
                play.stop()

        self.assertTrue([p for p in played[:20] if p[1] == FrameType.DEPTH and p[5] is not None and p[5].poses is not None])
        start = next(i for i, p in enumerate(played) if p[1] == FrameType.VIDEO and p[2] > 150)
        after = played[start:]
        self.assertGreater(len(after), 10)
        self.assertLess(start, switched)
        for p in after:
            self.assertEqual(p[1], FrameType.VIDEO)
            self.assertGreater(p[2], 150)
            assert p[5] is not None and p[3] is not None
            self.assertIsNone(p[5].poses)
            self.assertGreaterEqual(p[3], 500.0)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class TrackTest(unittest.TestCase):
    def test_a_chunk_declares_its_tracks_and_a_folder_reads_them_back(self) -> None:
        def with_parts(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit_frame(cam_frame(0, 40, t))
                rec.submit_tracklets(cam_tracklets(0, t))
                rec.submit_poses(poses(t), {0: t}, t + 0.05)
                time.sleep(0.003)

        def color_only(rec: Recorder) -> None:
            for i in range(20):
                rec.submit_frame(cam_frame(0, 200, 500.0 + i / FPS))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            held = record(root, [Track.VIDEO], 1, with_parts, 'held', expect=(True, True))
            none = record(root, [Track.VIDEO], 1, color_only, 'none', expect=(False, False))
            beside = record(root, [Track.VIDEO], 1, with_parts, 'beside', Container.MP4, expect=(True, False))
            folders = RecordingFolder.find(root / 'recordings')
            held_info = read_metadata(held / make_chunk_name(0, 0)).info
            none_info = read_metadata(none / make_chunk_name(0, 0)).info
            held_frames = read_metadata(held / make_chunk_name(0, 0)).frames
            beside_info = read_metadata(beside / make_file_name(0, Track.VIDEO, 0, Container.MP4.value)).info
            probed = {name: folders[name].probe(Container.MP4.value) for name in (held.name, none.name, beside.name)}

        assert held_info is not None and none_info is not None and beside_info is not None
        self.assertEqual((held_info.tracklets, held_info.poses), (True, True))
        self.assertEqual((none_info.tracklets, none_info.poses), (False, False))
        self.assertEqual((beside_info.tracklets, beside_info.poses), (True, False))
        self.assertTrue(all(f.tracklets is not None for f in held_frames))
        self.assertTrue(any(f.poses is not None for f in held_frames))
        self.assertEqual(probed[held.name].tracks, {Track.VIDEO, Track.TRACKLETS, Track.POSES})
        self.assertEqual(probed[none.name].tracks, {Track.VIDEO})
        self.assertEqual(probed[beside.name].tracks, {Track.VIDEO, Track.TRACKLETS})
        self.assertEqual(probed[held.name].chunk_frames, [20])


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class StraightImageTest(unittest.TestCase):
    def test_straightened_tracklets_play_back_as_recorded_and_a_straightened_chunk_is_not_straightened_again(self) -> None:
        """Tracklets in the straight image are recorded as they come and played back marked so; the video of a chunk
        straightened when delivered gets no reprojection in replay, one not straightened gets the tilt's. The chunk
        takes it from its frames, and its frames played say it again, so a recording of them does."""
        def feed(straightened: bool) -> Callable[[Recorder], None]:
            def frames_and_tracklets(rec: Recorder) -> None:
                for i in range(20):
                    t: float = 100.0 + i / FPS
                    rec.submit_frame(cam_frame(0, 40, t, straightened))
                    rec.submit_tracklets(cam_tracklets(0, t, straightened=True))
                    time.sleep(0.003)
            return frames_and_tracklets

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            results: dict[bool, tuple[ChunkInfo | None, list[CameraTracklets], list[CameraFrame]]] = {}
            for straightened in (True, False):
                recording = record(root, [Track.VIDEO], 1, feed(straightened), f'straight_{straightened}', expect=(True, False))
                info = read_metadata(recording / make_chunk_name(0, 0)).info
                play = player(root, 1)
                play.settings.folder = recording.name
                settings = replay.ReplayCameraSettings()
                settings.initialize()
                camera = replay.Camera(play, settings, settings.sensor, settings.imu, tilt_correction=TiltCorrection(True))
                messages: list[CameraTracklets] = []
                frames: list[CameraFrame] = []
                camera.add_tracklet_callback(messages.append)
                camera.add_frame_callback(frames.append)
                camera.start()
                play.start()
                try:
                    deadline = time.perf_counter() + 10.0
                    while len(messages) < 10 and time.perf_counter() < deadline:
                        time.sleep(0.01)
                finally:
                    play.settings.stop = True
                    play.stop()
                    camera.stop()
                    camera.join(1.0)
                results[straightened] = (info, messages, frames)

        for straightened, (info, messages, frames) in results.items():
            assert info is not None
            self.assertEqual((info.straightened, info.tracklets), (straightened, True))
            self.assertGreaterEqual(len(messages), 10)
            self.assertTrue(all(m.straightened for m in messages))
            self.assertTrue(all(m.tracklets[0].roi == cam_tracklets(0, 0.0).tracklets[0].roi for m in messages))
            reprojections = [f.reprojection for f in frames if f.kind == FrameType.VIDEO]
            self.assertTrue(all(f.straightened == straightened for f in frames))
            if straightened:
                self.assertTrue(all(r is None for r in reprojections))
            else:
                self.assertTrue(any(r is not None for r in reprojections))


    def test_an_oak_d_chunk_keeps_its_readings_and_its_info_comes_before_its_first_frame(self) -> None:
        """An OAK-D's frames, straightened when delivered and without a lens, keep their readings; the player hands
        the chunk's clip info, with the first frame's readings, before that frame."""
        def oak_d(rec: Recorder) -> None:
            for i in range(10):
                t: float = 100.0 + i / FPS
                rec.submit_frame(CameraFrame(0, FrameType.VIDEO, np.full((240, 320, 3), 40, np.uint8), t,
                                             readings=FrameReadings(15.0 + i, -1.0, 8000, 400), arrival=t + 0.01,
                                             straightened=True))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [Track.VIDEO], 1, oak_d)
            metadata = read_metadata(recording / make_chunk_name(0, 0))
            play = player(root, 1)
            play.settings.folder = recording.name
            events: list[object] = []
            play.add_info_callback(events.append)
            play.add_frame_callback(events.append)
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while len(events) < 3 and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()

        assert metadata.info is not None
        self.assertEqual((metadata.info.straightened, metadata.info.intrinsics), (True, None))
        self.assertEqual([frame.readings for frame in metadata.frames],
                         [FrameReadings(15.0 + i, -1.0, 8000, 400) for i in range(10)])
        self.assertEqual(events[0], ClipInfo(0, True, FrameReadings(15.0, -1.0, 8000, 400), (320, 240), None, False))
        self.assertTrue(all(isinstance(event, ClipFrame) for event in events[1:]))


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class PlayersTest(unittest.TestCase):
    @staticmethod
    def play(tracks: list[Track] | None) -> tuple[ChunkInfo | None, list[CameraTracklets]]:
        """A recording of a camera that held player 2, played by a player of `tracks` (every track for None): the
        chunk's info and the tracklets the replay camera handed on."""
        def held(t: float) -> dict[int, Tracklet[None]]:
            return {2: Tracklet(0, 2, timestamp=t, created_at=100.0, last_active=t, status=TrackingStatus.TRACKED,
                                roi=cam_tracklets(0, t).tracklets[0].roi, device_id=1, device_age=3)}

        def feed(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit_frame(cam_frame(0, 40, t, True))
                message = cam_tracklets(0, t)
                rec.submit_tracklets(replace(message, tracklets=[replace(message.tracklets[0], track_id=2)], players=held(t)))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [Track.VIDEO], 1, feed, 'players', expect=(True, False, True))
            info = read_metadata(recording / make_chunk_name(0, 0)).info
            play = player(root, 1, tracks)
            play.settings.folder = recording.name
            settings = replay.ReplayCameraSettings()
            settings.initialize()
            camera = replay.Camera(play, settings, settings.sensor, settings.imu)
            messages: list[CameraTracklets] = []
            camera.add_tracklet_callback(messages.append)
            camera.start()
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while len(messages) < 10 and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()
                camera.stop()
                camera.join(1.0)
        return info, messages

    def test_the_players_play_back_as_recorded_on_the_play_clock(self) -> None:
        """The players a camera held come back with each frame's tracklets as they were recorded: their slot, status
        and box, and their times as far from the message's as they were."""
        info, messages = self.play(None)
        assert info is not None
        self.assertTrue(info.players)
        self.assertGreaterEqual(len(messages), 10)
        for m in messages:
            assert m.players is not None
            self.assertEqual([t.track_id for t in m.tracklets], [2])
            player_2 = m.players[2]
            self.assertEqual((player_2.track_id, player_2.status, player_2.roi, player_2.device_id),
                             (2, TrackingStatus.TRACKED, m.tracklets[0].roi, 1))
            self.assertAlmostEqual(player_2.timestamp, m.timestamp, places=6)
            self.assertAlmostEqual(player_2.last_active, m.timestamp, places=6)
        first, last = messages[0].players, messages[-1].players
        assert first is not None and last is not None
        self.assertAlmostEqual(first[2].created_at, last[2].created_at, places=6)

    def test_an_app_that_does_not_name_the_players_plays_none(self) -> None:
        """The recording holds players; an app that plays the tracklets but names no players gets the tracklets alone."""
        _, messages = self.play([Track.VIDEO, Track.TRACKLETS])
        self.assertGreaterEqual(len(messages), 10)
        for m in messages:
            self.assertEqual([t.track_id for t in m.tracklets], [2])
            self.assertIsNone(m.players)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class DepthStepTest(unittest.TestCase):
    def test_a_chunk_plays_its_depth_in_the_unit_it_was_recorded_in(self) -> None:
        """Recorded in 6 mm steps and played by a reader whose own step is 3: the file's unit is taken."""
        count: int = 20

        def with_depth(rec: Recorder) -> None:
            for i in range(count):
                t: float = 100.0 + i / FPS
                rec.submit_frame(cam_frame(0, 40, t))
                rec.submit_frame(depth_frame(3000, t, size=(160, 120)))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            with patch('modules.video.stream.depth_frame.DEPTH_STEP_MM', 6), patch('modules.recording.recorder.DEPTH_STEP_MM', 6):
                recording = record(root, [Track.VIDEO, Track.DEPTH], 1, with_depth)
            info = read_metadata(recording / make_chunk_name(0, 0)).info
            play = player(root, 1)
            play.settings.folder = recording.name
            played: list[Played] = []
            collect(play, played)
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                while len([p for p in played if p[1] == FrameType.DEPTH]) < count and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()

        assert info is not None
        self.assertEqual(info.depth_step_mm, 6)
        depths = [p[2] for p in played if p[1] == FrameType.DEPTH]
        self.assertGreaterEqual(len(depths), count)
        self.assertLess(abs(float(np.median(depths)) - 3000), 40)
        values = info_values(info)
        del values['depth_step_mm']
        without = parse_metadata(json.dumps(values)).info           # a chunk from before it
        assert without is not None
        self.assertEqual(without.depth_step_mm, 3)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class DroppedCaptureTest(unittest.TestCase):
    def test_a_capture_dropped_for_the_bound_keeps_the_streams_and_metadata_alike(self) -> None:
        def flood(rec: Recorder) -> None:
            with patch('modules.recording.recorder.HELD', 4 * (240 * 320 * 3 + 120 * 160 * (2 + 1))):
                for i in range(120):
                    t: float = 100.0 + i / FPS
                    rec.submit_frame(cam_frame(0, i * 2 % 250, t))
                    rec.submit_frame(depth_frame(1000 + i * 30, t, size=(160, 120)))
                time.sleep(0.5)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [Track.VIDEO, Track.DEPTH], 1, flood)
            path = recording / make_chunk_name(0, 0)
            lines = len(read_metadata(path).frames)
            self.assertLess(lines, 120)             # some were dropped
            self.assertEqual(stream_frames(path, 0), lines)
            self.assertEqual(stream_frames(path, 1), lines)
            self.assertEqual(stream_frames(path, 2), lines)

    def test_captures_whose_depth_has_no_confidence_are_dropped_and_the_tracks_stay_alike(self) -> None:
        """The chunk's first capture among them."""
        counted: list[int] = []

        def faulty(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit_frame(cam_frame(0, 40, t))
                depth = depth_frame(1000, t, size=(160, 120))
                rec.submit_frame(replace(depth, confidence=None) if i in (0, 7) else depth)
                time.sleep(0.003)
            rec.recording_join.settle()
            rec._update_counts()
            counted.append(rec._drop_warning.total)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            with self.assertLogs('modules.recording.recorder', 'ERROR'):
                recording = record(Path(folder), [Track.VIDEO, Track.DEPTH], 1, faulty)
            path = recording / make_chunk_name(0, 0)
            metadata = read_metadata(path)
            frames = [stream_frames(path, stream) for stream in (0, 1, 2)]
        assert metadata.info is not None
        self.assertEqual(counted, [2])
        self.assertEqual((metadata.info.depth, metadata.info.confidence), (True, True))
        self.assertEqual((len(metadata.frames), frames), (18, [18, 18, 18]))


if __name__ == '__main__':
    unittest.main()
