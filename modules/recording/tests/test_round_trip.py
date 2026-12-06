"""One camera recorded with the producers' codecs and played back through the real encoders, the merge and the player,
where the iGPU is there: a split, the recorded time and each picture's own latency, color only, two recordings, a
chunk's tracks, a picture that never came, the straight image's tracklets and flag, the players a camera held, the
depth's unit, captures dropped for the bound."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import (COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, PLAYERS_TRACK, READINGS_TRACK, TRACKLETS_TRACK, CameraFrame,
                            CameraTrackInfo, CameraTracklets, FrameReadings, FrameType, TiltCorrection, Tracklet, TrackingStatus,
                            TrackletTrackCodec, line_readings, recorded_readings, replay)
from modules.camera import track_codec
from modules.perception import POSES_TRACK
from modules.recording import Capture, Container, Recorder, ChunkSettings, TrackCodec, read_captures, read_line_track
from modules.recording.chunk import CAPTURES, make_chunk_name, make_track_name, LINE_SUFFIX, tags_headers
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.recorder import RecState
from modules.recording.tests.recordings import (CAMERA, DEPTH_CAMERA, LENS, POSES, TRACKLETS, FPS, Played, cam_frame, cam_tracklets,
                                                collect, depth_frame, headers, player, pose_item, record, recorder, stream_frames,
                                                stream_images, stream_packets, video_frame)

PICTURES: tuple[str, str, str] = (COLOR_TRACK, DEPTH_TRACK, CONFIDENCE_TRACK)


def run(rec: Recorder, body: Callable[[], None], deadline: float = 10.0) -> None:
    """`body` while `rec` records, then the stop and the merge waited for."""
    rec.start()
    rec.settings.start = True
    end: float = time.perf_counter() + deadline
    while rec._get_state() != RecState.REC and time.perf_counter() < end:
        time.sleep(0.01)
    body()
    rec.settings.stop = True
    while rec._get_state() != RecState.IDLE and time.perf_counter() < end + 10.0:
        time.sleep(0.01)
    rec.stop()


def play_until(play, done: Callable[[], bool], seconds: float = 10.0) -> None:
    play.start()
    try:
        deadline = time.perf_counter() + seconds
        while not done() and time.perf_counter() < deadline:
            time.sleep(0.01)
    finally:
        play.settings.stop = True
        play.stop()


def replayed(play, camera: replay.Camera, done: Callable[[], bool]) -> None:
    """The replay camera and its player run until `done`."""
    camera.start()
    try:
        play_until(play, done)
    finally:
        camera.stop()
        camera.join(1.0)


def replay_settings() -> replay.ReplayCameraSettings:
    settings = replay.ReplayCameraSettings()
    settings.initialize()
    return settings


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class RoundTripTest(unittest.TestCase):
    def test_a_split_keeps_the_streams_in_step_across_chunks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            rec = recorder([DEPTH_CAMERA], str(root / 'temp'), 'recordings', str(root), chunks=True)
            assert rec.chunk_settings is not None

            def body() -> None:
                time.sleep(0.1)
                for i in range(30):
                    rec.submit(DEPTH_CAMERA, video_frame(i))
                    rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, float(i), 100 + i * 3))
                    time.sleep(0.002)
                assert rec.chunk_settings is not None
                ChunkSettings.split.fire(rec.chunk_settings)
                end = time.perf_counter() + 5.0
                while rec.split_requested.is_set() and time.perf_counter() < end:
                    time.sleep(0.01)
                time.sleep(0.2)
                for i in range(30, 50):
                    rec.submit(DEPTH_CAMERA, video_frame(i))
                    rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, float(i), 100 + i * 3))
                    time.sleep(0.002)
            run(rec, body)

            recording = next((root / 'recordings').iterdir())
            self.assertEqual(sorted(p.name for p in recording.iterdir()), [make_chunk_name(0, 0), make_chunk_name(0, 1)])
            for chunk, count, first in ((0, 30, 0), (1, 20, 30)):
                path = recording / make_chunk_name(0, chunk)
                for track in PICTURES:
                    self.assertEqual(stream_frames(path, track), count)
                captures = read_captures(path)
                self.assertEqual(len(captures.lines), count)
                assert captures.info is not None
                self.assertEqual([h.name for h in captures.info.pictures], list(PICTURES))
                confidences = stream_images(path, CONFIDENCE_TRACK)
                self.assertEqual(len(confidences), count)
                for i, image in enumerate(confidences):       # back within a few levels
                    self.assertLess(abs(float(np.median(image)) - (100 + (first + i) * 3)), 4.0)
            readings = read_line_track(recording / make_chunk_name(0, 1), READINGS_TRACK)
            assert readings is not None
            first_readings = line_readings(readings.samples[0])
            assert first_readings is not None
            self.assertEqual(first_readings.tilt, 0.0)     # frame 30 opens chunk 1
            self.assertEqual(list((root / 'temp').rglob('*.*')), [])

    def test_a_recording_plays_back_in_step_each_picture_with_its_own_latency(self) -> None:
        count = 40
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:   # a stopped decoder holds its file for a moment
            root = Path(folder)
            rec = recorder([DEPTH_CAMERA], str(root / 'temp'), 'recordings', str(root))

            def body() -> None:
                for i in range(count):
                    rec.submit(DEPTH_CAMERA, video_frame(i, i / 60.0))
                    rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, i / 60.0))
                    time.sleep(0.002)
            run(rec, body)

            chunks = list((root / 'recordings').glob('*/' + make_chunk_name(0, 0)))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(sorted(p.name for p in chunks[0].parent.iterdir()), [make_chunk_name(0, 0)])
            self.assertEqual(video.probe(str(chunks[0]), COLOR_TRACK).frames, count)
            captures = read_captures(chunks[0])
            assert captures.info is not None
            self.assertEqual(captures.info.fps, 60.0)
            color = captures.info.pictures[0]
            self.assertEqual(color.info, {'width': 896, 'height': 720, 'intrinsics': LENS, 'mirror': False, 'straightened': False})
            line = captures.lines[3]
            self.assertAlmostEqual(line.latencies[COLOR_TRACK] or 0.0, 0.01)
            self.assertAlmostEqual(line.latencies[DEPTH_TRACK] or 0.0, 0.02)
            readings = read_line_track(chunks[0], READINGS_TRACK)
            assert readings is not None
            self.assertEqual(line_readings(readings.samples[3]), FrameReadings(-27.0, 1.0, 1000, 100))
            self.assertAlmostEqual(readings.samples[3].latency or 0.0, 0.01)

            play = player(root, 1)
            play.settings.folder = chunks[0].parent.name
            played: list[Played] = []
            moments: list[tuple[float, float]] = []      # when each capture came, and its capture on the play's clock
            collect(play, played)
            play.add_capture_callback(lambda capture: moments.append((time.perf_counter(), capture.timestamp)))
            play_until(play, lambda: len(played) >= 2 * count)

        depths = [p for p in played if p[1] == FrameType.DEPTH]
        colors = [p for p in played if p[1] == FrameType.VIDEO]
        self.assertGreaterEqual(len(depths), count)
        self.assertEqual(len(depths), len(colors))
        for i in range(count):
            self.assertLess(abs(depths[i][2] - (1000 + i * 30)), 40)
            capture: Capture = depths[i][5]
            self.assertEqual(recorded_readings(capture), FrameReadings(-30.0 + i, 1.0, 1000, 100))
            self.assertAlmostEqual(capture.latencies[COLOR_TRACK] or 0.0, 0.01)
            self.assertAlmostEqual(capture.latencies[DEPTH_TRACK] or 0.0, 0.02)
            self.assertAlmostEqual(capture.latencies[CONFIDENCE_TRACK] or 0.0, 0.02)
        # On the recorded time: 1/60 s apart as recorded, not 1/120 as `fps` says, each at its capture
        steps = np.diff(np.array([captured for _, captured in moments[:count]], dtype=np.float64))
        np.testing.assert_allclose(steps, 1.0 / 60.0, atol=1e-6)
        lags = [came - captured for came, captured in moments[:count]]
        self.assertGreaterEqual(min(lags), 0.0)
        self.assertLess(float(np.median(lags)), 0.015)

    def test_a_color_only_recording_is_one_chunk_with_its_captures(self) -> None:
        count = 20
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            rec = recorder([CAMERA], str(root / 'temp'), 'recordings', str(root))

            def body() -> None:
                for i in range(count):
                    rec.submit(CAMERA, video_frame(i))
                    rec.submit(CAMERA, depth_frame(1000, float(i)))      # a camera without depth records none
                    time.sleep(0.002)
            run(rec, body)

            chunks = list((root / 'recordings').glob('*/' + make_chunk_name(0, 0)))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(stream_frames(chunks[0], COLOR_TRACK), count)
            captures = read_captures(chunks[0])
            assert captures.info is not None
            self.assertEqual([h.name for h in captures.info.pictures], [COLOR_TRACK])
            self.assertEqual(len(captures.lines), count)
            self.assertEqual(set(captures.lines[0].latencies), {COLOR_TRACK})


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class MissingPictureTest(unittest.TestCase):
    def test_a_depth_that_never_came_is_absent_from_its_capture(self) -> None:
        """Its stream holds an empty picture, so the streams count alike, and its capture's line says it never came."""
        count, lost = 20, (5, 6)

        def feed(rec: Recorder) -> None:
            for i in range(count):
                t: float = 100.0 + i / FPS
                rec.submit(DEPTH_CAMERA, cam_frame(0, 40, t))
                if i not in lost:
                    rec.submit(DEPTH_CAMERA, depth_frame(3000, t, size=(160, 120)))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [DEPTH_CAMERA], 1, feed)
            path = recording / make_chunk_name(0, 0)
            captures = read_captures(path)
            frames = [stream_frames(path, track) for track in PICTURES]
            play = player(root, 1)
            play.settings.folder = recording.name
            played: list[Capture] = []
            play.add_capture_callback(played.append)
            play_until(play, lambda: len(played) >= count)

        self.assertEqual(frames, [count] * 3)
        self.assertEqual([i for i, line in enumerate(captures.lines) if DEPTH_TRACK not in line.latencies], list(lost))
        first = played[:count]
        self.assertEqual([c.source_frame.number for c in first if DEPTH_TRACK not in c.pictures], list(lost))
        for capture in first:
            self.assertEqual(DEPTH_TRACK in capture.latencies, DEPTH_TRACK in capture.pictures)
            self.assertEqual([f.kind for f in DEPTH_CAMERA.decode(capture)],
                             [FrameType.VIDEO] if DEPTH_TRACK not in capture.pictures else [FrameType.VIDEO, FrameType.DEPTH])


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class ConfidencePlaybackTest(unittest.TestCase):
    def test_the_confidence_plays_back_on_its_depth_and_a_seek_finds_all_three_whole(self) -> None:
        """Keyframes apart as the settings files record them: a seek goes to a color keyframe, so the depth and its
        confidence need theirs there. Each stream tells the frame: the depth 1000 + 30 per frame, the confidence
        50 + 2 per frame."""
        count: int = 90
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            rec = recorder([DEPTH_CAMERA], str(root / 'temp'), 'recordings', str(root), keyframe_interval=30)

            def body() -> None:
                for i in range(count):
                    rec.submit(DEPTH_CAMERA, video_frame(i, i / 30.0))
                    rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, i / 30.0, 50 + i * 2))
                    time.sleep(0.002)
            run(rec, body)

            chunk = next((root / 'recordings').glob('*/' + make_chunk_name(0, 0)))
            keyframes = [sorted(pts for pts, key in stream_packets(chunk, track) if key) for track in PICTURES]
            self.assertEqual(keyframes[2], keyframes[0])
            self.assertEqual(keyframes[1], keyframes[0])

            play = player(root, 1)
            play.settings.fps = 30.0
            play.settings.folder = chunk.parent.name
            depths: list[tuple[int, float | None]] = []      # each depth's frame, and its confidence's median

            def on_capture(capture: Capture) -> None:
                for frame in DEPTH_CAMERA.decode(capture):
                    if frame.kind == FrameType.DEPTH:
                        depths.append((round((int(np.median(frame.image)) - 1000) / 30),
                                       float(np.median(frame.confidence)) if frame.confidence is not None else None))
            play.add_capture_callback(on_capture)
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
                rec.submit(CAMERA, cam_frame(0, 60 + i * 4, 100.0 + i / FPS))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [CAMERA], 1, color, codec=video.ClipCodec.HEVC)
            chunk = recording / make_chunk_name(0, 0)
            self.assertTrue(chunk.is_file())
            info = video.probe(str(chunk), COLOR_TRACK)
            self.assertEqual(info.frames, count)
            self.assertAlmostEqual(info.fps, FPS)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class TwoRecordingsTest(unittest.TestCase):
    def test_the_second_recording_takes_nothing_of_the_first(self) -> None:
        def with_poses(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit(DEPTH_CAMERA, cam_frame(0, 40, t))
                rec.submit(DEPTH_CAMERA, depth_frame(3000, t, size=(160, 120)))
                rec.submit(POSES, pose_item(t))
                time.sleep(0.003)

        def color_only(rec: Recorder) -> None:
            for i in range(20):
                rec.submit(CAMERA, cam_frame(0, 200, 500.0 + i / FPS))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            first = record(root, [DEPTH_CAMERA, POSES], 1, with_poses)
            second = record(root, [CAMERA], 1, color_only, 'second')
            play = player(root, 1, headers([DEPTH_CAMERA, POSES]))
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

        with_lines = [p for p in played[:20] if p[1] == FrameType.DEPTH and POSES_TRACK in p[5].lines]
        self.assertTrue(with_lines)
        for p in with_lines:       # a following line at its capture's time
            self.assertEqual(p[5].lines[POSES_TRACK].timestamp, p[3])
        start = next(i for i, p in enumerate(played) if p[1] == FrameType.VIDEO and p[2] > 150)
        after = played[start:]
        self.assertGreater(len(after), 10)
        self.assertLess(start, switched)
        for p in after:
            self.assertEqual(p[1], FrameType.VIDEO)
            self.assertGreater(p[2], 150)
            assert p[3] is not None
            self.assertNotIn(POSES_TRACK, p[5].lines)
            self.assertGreaterEqual(p[3], 500.0)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class TrackTest(unittest.TestCase):
    def test_a_chunk_declares_its_tracks_and_a_folder_reads_them_back(self) -> None:
        def with_parts(codecs: list[TrackCodec]) -> Callable[[Recorder], None]:
            def feed(rec: Recorder) -> None:
                for i in range(20):
                    t: float = 100.0 + i / FPS
                    rec.submit(CAMERA, cam_frame(0, 40, t))
                    rec.submit(TRACKLETS, cam_tracklets(0, t))
                    rec.submit(POSES, pose_item(t))
                    time.sleep(0.003)
            return feed

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            held = record(root, [CAMERA, TRACKLETS, POSES], 1, with_parts([]), 'held')
            none = record(root, [CAMERA], 1, with_parts([]), 'none')
            beside = record(root, [CAMERA, TRACKLETS], 1, with_parts([]), 'beside', Container.MP4)
            folders = RecordingFolder.find(root / 'recordings')
            held_chunk = held / make_chunk_name(0, 0)
            tags = tags_headers(video.probe(str(held_chunk), COLOR_TRACK).tags)
            held_captures = read_captures(held_chunk)
            tracklets = read_line_track(held_chunk, TRACKLETS_TRACK)
            poses = read_line_track(held_chunk, POSES_TRACK)
            none_tracklets = read_line_track(none / make_chunk_name(0, 0), TRACKLETS_TRACK)
            beside_files = sorted(p.name for p in beside.iterdir())
            probed = {name: folders[name].probe() for name in (held.name, none.name, beside.name)}

        assert tags is not None and tracklets is not None and poses is not None
        self.assertEqual([h.name for h in tags], [COLOR_TRACK, READINGS_TRACK, TRACKLETS_TRACK, POSES_TRACK])
        self.assertIsNone(none_tracklets)
        times = [line.timestamp for line in held_captures.lines]
        self.assertEqual([s.timestamp for s in tracklets.samples], times)
        self.assertTrue(poses.samples and all(s.timestamp in times for s in poses.samples))
        self.assertEqual(beside_files, sorted([*(make_track_name(0, track, 0, LINE_SUFFIX)
                                                 for track in (CAPTURES, READINGS_TRACK, TRACKLETS_TRACK)),
                                               make_track_name(0, COLOR_TRACK, 0, Container.MP4.value)]))
        self.assertEqual(set(probed[held.name].headers), {COLOR_TRACK, READINGS_TRACK, TRACKLETS_TRACK, POSES_TRACK})
        self.assertEqual(set(probed[none.name].headers), {COLOR_TRACK, READINGS_TRACK})
        self.assertEqual(set(probed[beside.name].headers), {COLOR_TRACK, READINGS_TRACK, TRACKLETS_TRACK})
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
                    rec.submit(CAMERA, cam_frame(0, 40, t, straightened))
                    rec.submit(TRACKLETS, cam_tracklets(0, t, straightened=True))
                    time.sleep(0.003)
            return frames_and_tracklets

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            results: dict[bool, tuple[CameraTrackInfo, list[CameraTracklets], list[CameraFrame]]] = {}
            for straightened in (True, False):
                recording = record(root, [CAMERA, TRACKLETS], 1, feed(straightened), f'straight_{straightened}')
                info = read_captures(recording / make_chunk_name(0, 0)).info
                assert info is not None
                play = player(root, 1, headers([CAMERA, TRACKLETS]))
                play.settings.folder = recording.name
                settings = replay_settings()
                camera = replay.Camera(play, CAMERA, TRACKLETS, settings, settings.sensor, settings.imu,
                                       tilt_correction=TiltCorrection(True))
                messages: list[CameraTracklets] = []
                frames: list[CameraFrame] = []
                camera.add_tracklet_callback(messages.append)
                camera.add_frame_callback(frames.append)
                replayed(play, camera, lambda: len(messages) >= 10)
                results[straightened] = (CameraTrackInfo.of({h.name: h for h in info.pictures}), messages, frames)

        for straightened, (info, messages, frames) in results.items():
            self.assertEqual(info.straightened, straightened)
            self.assertGreaterEqual(len(messages), 10)
            self.assertTrue(all(m.straightened for m in messages))
            self.assertTrue(all(m.tracklets[0].roi == cam_tracklets(0, 0.0).tracklets[0].roi for m in messages))
            reprojections = [f.reprojection for f in frames if f.kind == FrameType.VIDEO]
            self.assertTrue(all(f.straightened == straightened for f in frames))
            if straightened:
                self.assertTrue(all(r is None for r in reprojections))
            else:
                self.assertTrue(any(r is not None for r in reprojections))

    def test_an_oak_d_chunk_keeps_its_readings_and_its_info_comes_before_its_first_capture(self) -> None:
        """An OAK-D's frames, straightened when delivered and without a lens, keep their readings; the player hands
        the chunk's first capture to the info callbacks before it hands it on."""
        def oak_d(rec: Recorder) -> None:
            for i in range(10):
                t: float = 100.0 + i / FPS
                rec.submit(CAMERA, CameraFrame(0, FrameType.VIDEO, np.full((240, 320, 3), 40, np.uint8), t,
                                               readings=FrameReadings(15.0 + i, -1.0, 8000, 400), arrival=t + 0.01,
                                               straightened=True))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA], 1, oak_d)
            readings = read_line_track(recording / make_chunk_name(0, 0), READINGS_TRACK)
            play = player(root, 1, CAMERA.headers)
            play.settings.folder = recording.name
            events: list[tuple[str, Capture]] = []
            play.add_info_callback(lambda capture: events.append(('info', capture)))
            play.add_capture_callback(lambda capture: events.append(('capture', capture)))
            play_until(play, lambda: len(events) >= 3)

        assert readings is not None
        self.assertEqual([line_readings(s) for s in readings.samples], [FrameReadings(15.0 + i, -1.0, 8000, 400) for i in range(10)])
        kind, first = events[0]
        self.assertEqual(kind, 'info')
        info = CameraTrackInfo.of(first.headers)
        self.assertEqual((info.straightened, info.intrinsics, info.size, info.mirror), (True, None, (320, 240), False))
        self.assertEqual(recorded_readings(first), FrameReadings(15.0, -1.0, 8000, 400))
        self.assertEqual([kind for kind, _ in events[1:]], ['capture'] * (len(events) - 1))
        self.assertIs(events[1][1], first)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class PlayersTest(unittest.TestCase):
    @staticmethod
    def play(codec: TrackletTrackCodec) -> list[CameraTracklets]:
        """A recording of a camera that held player 2, played with the tracklets' `codec`: the tracklets the replay
        camera handed on."""
        recorded = TrackletTrackCodec(players=True)

        def held(t: float) -> dict[int, Tracklet[None]]:
            return {2: Tracklet(0, 2, timestamp=t, created_at=100.0, last_active=t, status=TrackingStatus.TRACKED,
                                roi=cam_tracklets(0, t).tracklets[0].roi, device_id=1, device_age=3)}

        def feed(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit(CAMERA, cam_frame(0, 40, t, True))
                message = cam_tracklets(0, t)
                rec.submit(recorded, replace(message, tracklets=[replace(message.tracklets[0], track_id=2)], players=held(t)))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA, recorded], 1, feed, 'players')
            assert read_line_track(recording / make_chunk_name(0, 0), PLAYERS_TRACK) is not None
            play = player(root, 1, headers([CAMERA, codec]))
            play.settings.folder = recording.name
            settings = replay_settings()
            camera = replay.Camera(play, CAMERA, codec, settings, settings.sensor, settings.imu)
            messages: list[CameraTracklets] = []
            camera.add_tracklet_callback(messages.append)
            replayed(play, camera, lambda: len(messages) >= 10)
        return messages

    def test_the_players_play_back_as_recorded_on_the_play_clock(self) -> None:
        """The players a camera held come back with each frame's tracklets as they were recorded: their slot, status
        and box, and their times as far from the message's as they were."""
        messages = self.play(TrackletTrackCodec(players=True))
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
        messages = self.play(TRACKLETS)
        self.assertGreaterEqual(len(messages), 10)
        for m in messages:
            self.assertEqual([t.track_id for t in m.tracklets], [2])
            self.assertIsNone(m.players)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class DepthStepTest(unittest.TestCase):
    def test_a_chunk_plays_its_depth_in_the_unit_it_was_recorded_in(self) -> None:
        """Recorded in 6 mm steps and played by a codec whose own step is 3: the header's step is taken."""
        count: int = 20
        codes = track_codec.depth_codes

        def with_depth(rec: Recorder) -> None:
            for i in range(count):
                t: float = 100.0 + i / FPS
                rec.submit(DEPTH_CAMERA, cam_frame(0, 40, t))
                rec.submit(DEPTH_CAMERA, depth_frame(3000, t, size=(160, 120)))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            with patch.object(track_codec, 'DEPTH_STEP_MM', 6), patch.object(track_codec, 'depth_codes', lambda d: codes(d, 6)):
                recording = record(root, [DEPTH_CAMERA], 1, with_depth)
            info = read_captures(recording / make_chunk_name(0, 0)).info
            play = player(root, 1)
            play.settings.folder = recording.name
            played: list[Played] = []
            collect(play, played)
            play_until(play, lambda: len([p for p in played if p[1] == FrameType.DEPTH]) >= count)

        assert info is not None
        self.assertEqual(CameraTrackInfo.of({h.name: h for h in info.pictures}).step_mm, 6)
        depths = [p[2] for p in played if p[1] == FrameType.DEPTH]
        self.assertGreaterEqual(len(depths), count)
        self.assertLess(abs(float(np.median(depths)) - 3000), 40)


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class DroppedCaptureTest(unittest.TestCase):
    def test_a_capture_dropped_for_the_bound_keeps_the_streams_and_captures_alike(self) -> None:
        def flood(rec: Recorder) -> None:
            with patch('modules.recording.recorder.HELD', 4 * (240 * 320 * 3 + 120 * 160 * (2 + 1))):
                for i in range(120):
                    t: float = 100.0 + i / FPS
                    rec.submit(DEPTH_CAMERA, cam_frame(0, i * 2 % 250, t))
                    rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, t, size=(160, 120)))
                time.sleep(0.5)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [DEPTH_CAMERA], 1, flood)
            path = recording / make_chunk_name(0, 0)
            lines = len(read_captures(path).lines)
            self.assertLess(lines, 120)             # some were dropped
            for track in PICTURES:
                self.assertEqual(stream_frames(path, track), lines)

    def test_captures_whose_depth_has_no_confidence_are_dropped_and_the_tracks_stay_alike(self) -> None:
        """The chunk's first capture among them."""
        counted: list[int] = []

        def faulty(rec: Recorder) -> None:
            for i in range(20):
                t: float = 100.0 + i / FPS
                rec.submit(DEPTH_CAMERA, cam_frame(0, 40, t))
                depth = depth_frame(1000, t, size=(160, 120))
                rec.submit(DEPTH_CAMERA, replace(depth, confidence=None) if i in (0, 7) else depth)
                time.sleep(0.003)
            rec.recording_join.settle()
            rec._update_counts()
            counted.append(rec._drop_warning.total)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            with self.assertLogs('modules.recording.recorder', 'ERROR'):
                recording = record(Path(folder), [DEPTH_CAMERA], 1, faulty)
            path = recording / make_chunk_name(0, 0)
            captures = read_captures(path)
            frames = [stream_frames(path, track) for track in PICTURES]
        assert captures.info is not None
        self.assertEqual(counted, [2])
        self.assertEqual([h.name for h in captures.info.pictures], list(PICTURES))
        self.assertEqual((len(captures.lines), frames), (18, [18, 18, 18]))


if __name__ == '__main__':
    unittest.main()
