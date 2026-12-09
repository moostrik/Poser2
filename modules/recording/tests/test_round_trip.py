"""One camera recorded with the producers' codecs and played back through the real encoders, the finish and the player,
where the encoder is there: the recorded time and each picture's own latency, in each codec on the iGPU and the CPU,
color only, two recordings, a chunk's tracks, a picture that never came, the straight image's tracklets and flag, the
players a camera held, the depth's unit, captures dropped for the bound, and the player masks and the segmentation's
masks in each codec on the iGPU and the CPU."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np
import torch

from modules import video
from modules.camera import (COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, CAMERA_TRACK, PLAYERS_TRACK, TRACKLETS_TRACK, CameraFrame,
                            CameraMasks, CameraTrackInfo, CameraTracklets, FrameType, ImuReading, MASKS_TRACK, MasksTrackCodec, NO_SLOT,
                            SensorReading, TiltCorrection, Tracklet, TrackingStatus,
                            TrackletTrackCodec, line_imu, line_sensor, recorded_imu, recorded_sensor, replay)
from modules.camera import track_codec
from modules.perception import POSES_TRACK, Masks, segmentation
from modules.recording import Capture, Recorder, TrackCodec, read_captures, read_line_samples
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.recorder import RecState
from modules.recording.tests.recordings import (CAMERA, DEPTH_CAMERA, ENCODES, IGPU_RECORDS, LENS, POSES, TRACKLETS, FPS, Played, cam_frame, cam_tracklets,
                                                codec_tag, collect, depth_frame, files, headers, player, pose_item, record,
                                                recorder, records, stream_frames, stream_images, stream_packets, video_frame)
from modules.utils import Rect

PICTURES: tuple[str, str, str] = (COLOR_TRACK, DEPTH_TRACK, CONFIDENCE_TRACK)


def run(rec: Recorder, body: Callable[[], None], deadline: float = 10.0) -> None:
    """`body` while `rec` records, then the stop and the finish waited for."""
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


class RoundTripTest(unittest.TestCase):
    def test_a_recording_plays_back_in_step_each_picture_with_its_own_latency(self) -> None:
        """In each codec, on the iGPU and on the CPU, where its trial passes."""
        for codec, hardware in ENCODES:
            with self.subTest(codec=codec.name, hardware=hardware.name):
                if not records([DEPTH_CAMERA], codec, hardware):
                    self.skipTest(f'{hardware.name} encodes no recorded picture in {codec.name}')
                self.round_trip(codec, hardware)

    def round_trip(self, codec: video.ClipCodec, hardware: video.Hardware) -> None:
        count = 40
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:   # a stopped decoder holds its file for a moment
            root = Path(folder)
            rec = recorder([DEPTH_CAMERA], str(root / 'temp'), 'recordings', str(root), codec=codec, hardware=hardware)

            def body() -> None:
                for i in range(count):
                    rec.submit(DEPTH_CAMERA, video_frame(i, i / 60.0))
                    rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, i / 60.0))
                    time.sleep(0.002)
            run(rec, body)

            recordings = list((root / 'recordings').iterdir())
            self.assertEqual(len(recordings), 1)
            chunk = files(recordings[0])
            stream = video.probe(str(chunk.picture(COLOR_TRACK)))
            self.assertEqual((stream.frames, stream.fps), (count, 60.0))
            if codec == video.ClipCodec.HEVC:
                self.assertEqual(codec_tag(chunk.picture(COLOR_TRACK)), 'hvc1')
            captures = read_captures(chunk)
            assert captures.info is not None
            self.assertEqual(captures.info.fps, 60.0)
            color = captures.info.pictures[0]
            self.assertEqual(color.info, {'width': 896, 'height': 720, 'intrinsics': LENS, 'mirror': False, 'straightened': False})
            line = captures.lines[3]
            self.assertAlmostEqual(line.latencies[COLOR_TRACK] or 0.0, 0.01)
            self.assertAlmostEqual(line.latencies[DEPTH_TRACK] or 0.0, 0.02)
            imus = read_line_samples(chunk, CAMERA_TRACK)
            sensors = read_line_samples(chunk, CAMERA_TRACK)
            assert imus is not None and sensors is not None
            self.assertEqual((line_imu(imus[3]), line_sensor(sensors[3])), (ImuReading(-27.0, 1.0), SensorReading(1000, 100)))
            self.assertAlmostEqual(imus[3].latency or 0.0, 0.01)

            play = player(root, 1)
            play.settings.folder = recordings[0].name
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
            self.assertEqual((recorded_imu(capture), recorded_sensor(capture)), (ImuReading(-30.0 + i, 1.0), SensorReading(1000, 100)))
            self.assertAlmostEqual(capture.latencies[COLOR_TRACK] or 0.0, 0.01)
            self.assertAlmostEqual(capture.latencies[DEPTH_TRACK] or 0.0, 0.02)
            self.assertAlmostEqual(capture.latencies[CONFIDENCE_TRACK] or 0.0, 0.02)
        # On the recorded time: 1/60 s apart as recorded, not 1/120 as `fps` says, each at its capture
        steps = np.diff(np.array([captured for _, captured in moments[:count]], dtype=np.float64))
        np.testing.assert_allclose(steps, 1.0 / 60.0, atol=1e-6)
        lags = [came - captured for came, captured in moments[:count]]
        self.assertGreaterEqual(min(lags), 0.0)
        self.assertLess(float(np.median(lags)), 0.015)

    @unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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

            recordings = list((root / 'recordings').iterdir())
            self.assertEqual(len(recordings), 1)
            chunk = files(recordings[0])
            self.assertEqual(stream_frames(chunk.picture(COLOR_TRACK)), count)
            self.assertFalse(chunk.picture(DEPTH_TRACK).exists())
            captures = read_captures(chunk)
            assert captures.info is not None
            self.assertEqual([h.name for h in captures.info.pictures], [COLOR_TRACK])
            self.assertEqual(len(captures.lines), count)
            self.assertEqual(set(captures.lines[0].latencies), {COLOR_TRACK, CAMERA_TRACK})


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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
            path = files(recording)
            captures = read_captures(path)
            frames = [stream_frames(path.picture(track)) for track in PICTURES]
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


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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

            recording = next((root / 'recordings').iterdir())
            keyframes = [sorted(pts for pts, key in stream_packets(files(recording).picture(track)) if key) for track in PICTURES]
            self.assertEqual(keyframes[2], keyframes[0])
            self.assertEqual(keyframes[1], keyframes[0])

            play = player(root, 1)
            play.settings.fps = 30.0
            play.settings.folder = recording.name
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


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
class TrackTest(unittest.TestCase):
    def test_a_chunk_declares_its_tracks_and_a_folder_counts_its_frames(self) -> None:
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
            folders = RecordingFolder.find(root / 'recordings')
            held_chunk = files(held)
            held_captures = read_captures(held_chunk)
            tracklets = read_line_samples(held_chunk, TRACKLETS_TRACK)
            poses = read_line_samples(held_chunk, POSES_TRACK)
            none_tracklets = read_line_samples(files(none), TRACKLETS_TRACK)
            held_files = sorted(p.name for p in held.iterdir())
            probed = {held.name: folders[held.name].probe()}

        assert held_captures.info is not None and tracklets is not None and poses is not None
        self.assertEqual([h.name for h in held_captures.info.headers], [COLOR_TRACK, CAMERA_TRACK, TRACKLETS_TRACK, POSES_TRACK])
        self.assertIsNone(none_tracklets)
        times = [line.timestamp for line in held_captures.lines]
        self.assertEqual([s.timestamp for s in tracklets], times)
        self.assertTrue(poses and all(s.timestamp in times for s in poses))
        self.assertEqual(held_files, ['0_camera_000.csv', '0_captures_000.csv', '0_color_000.mp4', '0_headers_000.json',
                                      '0_poses_000.csv', '0_tracklets_000.csv'])
        self.assertEqual(probed[held.name], [20])


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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
                info = read_captures(files(recording)).info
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

    def test_an_oak_d_chunk_keeps_its_tilt_and_sensor_and_its_info_comes_before_its_first_capture(self) -> None:
        """An OAK-D's frames, straightened when delivered and without a lens, keep their tilt, roll, exposure and ISO; the player hands
        the chunk's first capture to the info callbacks before it hands it on."""
        def oak_d(rec: Recorder) -> None:
            for i in range(10):
                t: float = 100.0 + i / FPS
                rec.submit(CAMERA, CameraFrame(0, FrameType.VIDEO, np.full((240, 320, 3), 40, np.uint8), t,
                                               imu=ImuReading(15.0 + i, -1.0), sensor=SensorReading(8000, 400), arrival=t + 0.01,
                                               straightened=True))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA], 1, oak_d)
            imus = read_line_samples(files(recording), CAMERA_TRACK)
            sensors = read_line_samples(files(recording), CAMERA_TRACK)
            play = player(root, 1, CAMERA.headers)
            play.settings.folder = recording.name
            events: list[tuple[str, Capture]] = []
            play.add_info_callback(lambda capture: events.append(('info', capture)))
            play.add_capture_callback(lambda capture: events.append(('capture', capture)))
            play_until(play, lambda: len(events) >= 3)

        assert imus is not None and sensors is not None
        self.assertEqual([line_imu(s) for s in imus], [ImuReading(15.0 + i, -1.0) for i in range(10)])
        self.assertEqual([line_sensor(s) for s in sensors], [SensorReading(8000, 400)] * 10)
        kind, first = events[0]
        self.assertEqual(kind, 'info')
        info = CameraTrackInfo.of(first.headers)
        self.assertEqual((info.straightened, info.intrinsics, info.size, info.mirror), (True, None, (320, 240), False))
        self.assertEqual((recorded_imu(first), recorded_sensor(first)), (ImuReading(15.0, -1.0), SensorReading(8000, 400)))
        self.assertEqual([kind for kind, _ in events[1:]], ['capture'] * (len(events) - 1))
        self.assertIs(events[1][1], first)


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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
            assert read_line_samples(files(recording), PLAYERS_TRACK)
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


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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
            info = read_captures(files(recording)).info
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


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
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
            path = files(recording)
            lines = len(read_captures(path).lines)
            self.assertLess(lines, 120)             # some were dropped
            for track in PICTURES:
                self.assertEqual(stream_frames(path.picture(track)), lines)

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
            path = files(recording)
            captures = read_captures(path)
            frames = [stream_frames(path.picture(track)) for track in PICTURES]
        assert captures.info is not None
        self.assertEqual(counted, [2])
        self.assertEqual([h.name for h in captures.info.pictures], list(PICTURES))
        self.assertEqual((len(captures.lines), frames), (18, [18, 18, 18]))


LEVEL_TOLERANCE: int = 8        # gray levels a lossy picture's flat area may move
EDGE: int = 4                   # px of a flat area's edge left out of the comparison, where a lossy picture rings


def flat_levels(found: np.ndarray, expected: np.ndarray) -> float:
    """The largest move of a gray picture's levels inside its flat areas (`EDGE` px from any change)."""
    inside: np.ndarray = np.ones(expected.shape, bool)
    for shift in range(1, EDGE + 1):
        for axis in (0, 1):
            for step in (shift, -shift):
                inside &= np.roll(expected, step, axis) == expected
    return float(np.abs(found.astype(np.int16) - expected.astype(np.int16))[inside].max())


def play_captures(root: Path, recording: Path, codecs: list[TrackCodec], count: int) -> list[Capture]:
    """The captures a player of `codecs`' tracks hands over, until `count`."""
    play = player(root, 1, headers(codecs))
    play.settings.folder = recording.name
    captures: list[Capture] = []
    play.add_capture_callback(captures.append)
    play_until(play, lambda: len(captures) >= count)
    return captures


class MasksRoundTripTest(unittest.TestCase):
    """A camera pipeline's player masks recorded beside the color and played back, in each codec, on the iGPU and on
    the CPU, where its trial passes."""
    SLOTS: int = 3
    COUNT: int = 12

    @staticmethod
    def mask(i: int) -> np.ndarray:
        """Frame `i`'s mask: slot 0 on the left, slot `i` % 3 in the middle, nobody on the right."""
        image: np.ndarray = np.full((240, 320), NO_SLOT, np.uint8)
        image[40:200, 16:112] = 0
        image[40:200, 128:224] = i % 3
        return image

    def test_the_masks_and_their_slots_play_back_as_recorded(self) -> None:
        for codec, hardware in ENCODES:
            with self.subTest(codec=codec.name, hardware=hardware.name):
                masks_codec = MasksTrackCodec(self.SLOTS)
                if not records([CAMERA, masks_codec], codec, hardware):
                    self.skipTest(f'{hardware.name} encodes no recorded picture in {codec.name}')
                self.round_trip(masks_codec, codec, hardware)

    def round_trip(self, masks_codec: MasksTrackCodec, codec: video.ClipCodec, hardware: video.Hardware) -> None:
        def feed(rec: Recorder) -> None:
            for i in range(self.COUNT):
                t: float = 100.0 + i / FPS
                rec.submit(CAMERA, cam_frame(0, 40, t, True))
                rec.submit(masks_codec, CameraMasks(0, t, self.mask(i), frozenset({0, i % 3}), straightened=True))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA, masks_codec], 1, feed, codec=codec, hardware=hardware)
            if codec == video.ClipCodec.HEVC:
                self.assertEqual(codec_tag(files(recording).picture(MASKS_TRACK)), 'hvc1')
            captures = play_captures(root, recording, [CAMERA, masks_codec], self.COUNT)
        self.assertEqual(len(captures), self.COUNT)
        for i, capture in enumerate(captures):
            [masks] = masks_codec.decode(capture)
            self.assertEqual(masks.slots, frozenset({0, i % 3}))
            picture = capture.pictures[MASKS_TRACK]
            self.assertLessEqual(flat_levels(picture.image, track_codec.slot_levels(self.mask(i), self.SLOTS)), LEVEL_TOLERANCE)
            assert masks.image is not None
            self.assertGreater(float(np.mean(masks.image == self.mask(i))), 0.99)


@unittest.skipUnless(torch.cuda.is_available(), 'no CUDA')
class SegmentationMasksRoundTripTest(unittest.TestCase):
    """The segmentation's masks recorded beside the color and played back, in each codec, on the iGPU and on the CPU,
    where its trial passes."""
    TILE: tuple[int, int] = (64, 128)           # width, height
    IMAGE: tuple[int, int] = (320, 240)
    BOX: Rect = Rect(0.25, 0.5, 0.5, 0.25)      # whole pixels of `IMAGE`, as the boxes are recorded
    COUNT: int = 12

    def alpha(self, value: float) -> torch.Tensor:
        """A tile's mask: `value` in a block, 1 below it, 0 elsewhere."""
        width, height = self.TILE
        mask = torch.zeros((height, width), dtype=torch.float16, device='cuda')
        mask[16:64, 8:56] = value
        mask[64:112, 8:56] = 1.0
        return mask

    def test_the_masks_and_their_boxes_play_back_as_recorded(self) -> None:
        for codec, hardware in ENCODES:
            with self.subTest(codec=codec.name, hardware=hardware.name):
                masks_codec = segmentation.SegmentationMasksTrackCodec(2, self.TILE, [self.IMAGE])
                if not records([CAMERA, masks_codec], codec, hardware):
                    self.skipTest(f'{hardware.name} encodes no recorded picture in {codec.name}')
                self.round_trip(masks_codec, codec, hardware)

    def round_trip(self, masks_codec: segmentation.SegmentationMasksTrackCodec, codec: video.ClipCodec, hardware: video.Hardware) -> None:
        def feed(rec: Recorder) -> None:
            for i in range(self.COUNT):
                t: float = 100.0 + i / FPS
                rec.submit(CAMERA, cam_frame(0, 40, t, True))
                found = {3: segmentation.Image(self.alpha(0.5), None, t, box=self.BOX),
                         7: segmentation.Image(self.alpha(1.0), None, t, box=self.BOX)}
                rec.submit(masks_codec, Masks(0, t, found))
                time.sleep(0.003)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, [CAMERA, masks_codec], 1, feed, codec=codec, hardware=hardware)
            if codec == video.ClipCodec.HEVC:
                self.assertEqual(codec_tag(files(recording).picture(segmentation.SEGMENTATION_MASKS_TRACK)), 'hvc1')
            captures = play_captures(root, recording, [CAMERA, masks_codec], self.COUNT)
        self.assertEqual(len(captures), self.COUNT)
        expected = {track_id: (self.alpha(value) * 255.0).round().to(torch.uint8).cpu().numpy() for track_id, value in ((3, 0.5), (7, 1.0))}
        for capture in captures:
            [masks] = masks_codec.decode(capture)
            assert masks.masks is not None
            self.assertEqual(sorted(masks.masks), [3, 7])
            boxes = capture.lines[segmentation.SEGMENTATION_BOXES_TRACK]
            self.assertEqual([(row.get('tile'), row.get('track_id')) for row in boxes.rows], [('0', '3'), ('1', '7')])
            for track_id, image in masks.masks.items():
                self.assertEqual(image.box, self.BOX)
                assert image.mask is not None
                found = (image.mask.float() * 255.0).round().to(torch.uint8).cpu().numpy()
                self.assertLessEqual(flat_levels(found, expected[track_id]), LEVEL_TOLERANCE)


if __name__ == '__main__':
    unittest.main()
