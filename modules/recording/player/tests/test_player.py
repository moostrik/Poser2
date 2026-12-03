"""`Player`'s panel readouts: the playhead and the chunk at the frame shown, two timed chunks beside each other, and
back to 0 at a stop; the tracks the folder holds, and the warning of those it does not; a recording of two chunks
played."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import CameraFrame, ClipFrame, FrameType, RigCameraReadings
from modules.recording import Track, Player, PlayerSettings, Recorder, RecorderSettings, read_metadata
from modules.recording.chunk import ChunkMetadata
from modules.recording.player.play_clock import PlayClock
from modules.recording.player.recording_folder import FolderProbe, RecordingFolder, Timeline, write_in_out
from modules.recording.player.tests.test_frame_hand_over import FakeReaders
from modules.recording.replay import Camera as ReplayCamera
from modules.recording.tests.recordings import FPS, cam_frame, depth_frame, player, record


class ReadoutsTest(unittest.TestCase):
    def setUp(self) -> None:
        settings = PlayerSettings()
        settings.fps = 30.0
        self.player: Player = Player(settings, 1)
        self.player.timeline = Timeline.of([30, 30], [0.0, 1.0])

    def show(self, chunk: int, frame_id: int) -> None:
        """Camera 0's frame of a chunk handed over, and the readouts updated at once."""
        for stream in (Track.VIDEO, Track.DEPTH):
            self.player.hand_over.submit_frame(0, stream, np.zeros(2), chunk, frame_id)
        self.player._gui_update_time = 0.0
        self.player._update_readouts()

    def test_the_playhead_stays_in_the_ending_chunk_while_the_next_is_followed(self) -> None:
        self.player.hand_over.start(FakeReaders(0, {0: [10.0 + i / 30.0 for i in range(30)]}))
        self.player.hand_over.follow(FakeReaders(1, {0: [11.0 + i / 30.0 for i in range(30)]}))
        self.player._set_play_chunk(1)          # as `_follow` sets it, while chunk 0's frames still go out
        self.show(0, 25)
        self.assertEqual(self.player.settings.current_chunk, 0)
        self.assertAlmostEqual(self.player.settings.playhead[0], 25 / 30.0)
        self.show(1, 2)
        self.assertEqual(self.player.settings.current_chunk, 1)
        self.assertAlmostEqual(self.player.settings.playhead[0], 32 / 30.0)

    def test_a_stop_puts_the_readouts_back_to_0(self) -> None:
        self.player.settings.playhead = [1.5, 2.0]
        self.player.settings.current_chunk = 1
        self.player.start()
        try:
            self.player.settings.stop = True
            deadline: float = time.perf_counter() + 2.0
            while self.player.settings.playhead[0] != 0.0 and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            self.player.stop()
        self.assertEqual(self.player.settings.playhead, [0.0, 2.0])
        self.assertEqual(self.player.settings.current_chunk, 0)

    def test_before_a_frame_is_shown_the_readouts_wait(self) -> None:
        self.player.hand_over.start(FakeReaders(0, {0: [10.0]}))
        self.player.settings.playhead = [7.0, 2.0]
        self.player._update_readouts()
        self.assertEqual(self.player.settings.playhead, [7.0, 2.0])


class TracksTest(unittest.TestCase):
    def test_what_the_app_or_the_recording_says_is_not_saved(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.DEPTH, Track.TRACKLETS])
        settings.initialize()
        settings.held_tracks = [Track.VIDEO, Track.DEPTH]
        saved: dict = settings.to_dict()
        self.assertNotIn('expected_tracks', saved)
        self.assertNotIn('held_tracks', saved)

    def test_an_old_tracks_key_is_ignored(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.DEPTH])
        settings.update_from_dict({'tracks': ['VIDEO'], 'folder': 'take'})
        settings.initialize()
        self.assertEqual(settings.folder, 'take')
        self.assertNotIn('tracks', settings.to_dict())
        self.assertEqual(Player(settings, 1).tracks, [Track.VIDEO, Track.DEPTH])


class HeldTracksTest(unittest.TestCase):
    """The panel's list of the tracks the folder holds, through the player's thread; nothing is loaded."""

    def setUp(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.DEPTH])
        settings.initialize()
        self.player: Player = Player(settings, 1)
        self.player.folders = {'take': RecordingFolder('take', Path('no such folder'), 0)}
        for name in ('_load', '_finished_loading'):
            patcher = patch.object(Player, name, return_value=False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def wait_held(self, held: list[Track]) -> None:
        deadline: float = time.perf_counter() + 2.0
        while self.player.settings.held_tracks != held and time.perf_counter() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.player.settings.held_tracks, held)

    def test_empty_before_a_folder_opens_and_at_a_stop_its_tracks_at_each_start(self) -> None:
        held: list[Track] = [Track.VIDEO, Track.DEPTH, Track.TRACKLETS]
        self.assertEqual(self.player.settings.held_tracks, [])
        with patch.object(RecordingFolder, 'probe', return_value=FolderProbe([30], set(held))) as probe:
            self.player.start()
            try:
                self.assertEqual(self.player.settings.held_tracks, [])
                self.player.settings.folder = 'take'
                self.wait_held(held)
                self.player.settings.stop = True
                self.wait_held([])
                PlayerSettings.start.fire(self.player.settings)
                self.wait_held(held)
            finally:
                self.player.stop()
            self.assertEqual(probe.call_count, 1)       # a start after a stop does not probe

    def test_video_alone_for_a_missing_folder(self) -> None:
        self.player.start()
        try:
            self.player.settings.folder = 'take'
            self.wait_held([Track.VIDEO])
        finally:
            self.player.stop()


class MissingTracksTest(unittest.TestCase):
    """A folder that opens names the expected tracks it does not hold, in one warning."""

    def setUp(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.DEPTH, Track.POSES])
        settings.initialize()
        self.player: Player = Player(settings, 1)
        self.player.folders = {'take': RecordingFolder('take', Path('no such folder'), 0)}

    def open(self, held: set[Track]) -> None:
        with patch.object(RecordingFolder, 'probe', return_value=FolderProbe([30], held)):
            self.player._prepare_folder('take')

    def test_the_missing_tracks_are_named_in_one_warning_each_time_it_opens(self) -> None:
        for _ in range(2):
            with self.assertLogs('modules.recording.player.player', 'WARNING') as logs:
                self.open({Track.VIDEO})
            self.assertEqual([r.getMessage() for r in logs.records], ['take holds no DEPTH, POSES track'])

    def test_a_folder_with_every_expected_track_warns_of_none(self) -> None:
        with self.assertNoLogs('modules.recording.player.player', 'WARNING'):
            self.open({Track.VIDEO, Track.DEPTH, Track.POSES, Track.TRACKLETS})


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class TwoChunksTest(unittest.TestCase):
    """One camera's recording of two chunks, played through the real decoders; each test has a player of its own."""
    COUNTS: tuple[int, int] = (90, 45)
    LATENCY: float = 0.1        # s, longer than a loop takes: its last frames wait in a replay camera
    folder: tempfile.TemporaryDirectory
    recording: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)      # a stopped decoder holds its file for a moment
        cls.recording = record(Path(cls.folder.name), [Track.VIDEO], 1, cls.feed)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    @classmethod
    def feed(cls, rec: Recorder) -> None:
        for i in range(sum(cls.COUNTS)):
            if i == cls.COUNTS[0]:
                time.sleep(0.2)
                RecorderSettings.split.fire(rec.settings)
                wait_for(lambda: not rec.split_requested.is_set())
                time.sleep(0.2)
            frame = cam_frame(0, 40, 100.0 + i / FPS)
            rec.submit_frame(replace(frame, arrival=frame.timestamp + cls.LATENCY))
            time.sleep(0.003)

    def make_player(self) -> None:
        self.player: Player = player(Path(self.folder.name), 1)
        self.player.settings.folder = self.recording.name
        self.out: list[tuple[int, int]] = []            # each frame gone out: (chunk, frame)
        self.player.add_frame_callback(self.on_frame)

    def on_frame(self, clip: ClipFrame) -> None:
        assert clip.source_frame is not None
        self.out.append((clip.source_frame.chunk, clip.source_frame.number))

    def play(self, body: Callable[[], None]) -> None:
        """`body` while the player plays."""
        self.player.start()
        try:
            body()
        finally:
            self.player.settings.stop = True
            self.player.stop()

    def whole(self) -> list[tuple[int, int]]:
        return [(chunk, frame) for chunk, count in enumerate(self.COUNTS) for frame in range(count)]

    def test_the_clock_moved_while_the_next_chunk_waits_drops_nothing_and_keeps_the_order(self) -> None:
        for ms in (25, 45, 65):
            with self.subTest(ms=ms):
                self.make_player()

                def move() -> None:
                    self.assertTrue(wait_for(lambda: self.player.ending is not None, 10.0))
                    time.sleep(0.15)                        # the next chunk's first frame waits
                    ending = self.player.ending
                    assert ending is not None and ending.clock._origin is not None
                    with ending.clock._origin.lock:
                        ending.clock._origin.origin += ms / 1000.0
                    self.assertTrue(wait_for(lambda: len(self.out) >= len(self.whole()), 5.0), len(self.out))

                self.play(move)
                self.assertEqual(self.out[:len(self.whole())], self.whole())
                self.assertEqual(self.player._drop_warning.total, 0)

    def break_load(self, broken: Callable[[str, int], bool]) -> None:
        """The loads of the files (and their stream) `broken` says fail from here, as of a file that cannot be read."""
        def probe(path: str, stream: int = 0) -> video.StreamInfo:
            if broken(path, stream):
                raise RuntimeError('broken')
            return video.probe(path, stream)
        patcher = patch('modules.video.stream.stream_reader.probe', probe)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_what_runs_before_a_play_starts_does_not_make_its_first_frame_late(self) -> None:
        self.make_player()
        self.player.add_jump_callback(lambda: time.sleep(0.06))
        catches: list[int] = []
        catch_up = PlayClock.catch_up

        def counted(clock: PlayClock, cam_id: int, frame_id: int, now: float) -> float:
            catches.append(frame_id)
            return catch_up(clock, cam_id, frame_id, now)

        with patch.object(PlayClock, 'catch_up', counted):
            self.play(lambda: self.assertTrue(wait_for(lambda: len(self.out) >= 20, 10.0)))
        self.assertNotIn(0, catches)

    def test_a_chunk_change_and_a_loop_start_no_process_for_metadata(self) -> None:
        self.make_player()
        with patch('modules.recording.chunk.popen') as started:
            self.play(lambda: self.assertTrue(wait_for(lambda: len(self.out) >= len(self.whole()) + 100, 15.0)))
        self.assertEqual(self.out[:len(self.whole()) + 100], (self.whole() * 2)[:len(self.whole()) + 100])
        started.assert_not_called()

    def replayed(self, body: Callable[[], None]) -> list[CameraFrame]:
        """`body` while a replay camera plays the player's frames; those it sent."""
        readings = RigCameraReadings()
        readings.initialize()
        camera = ReplayCamera(self.player, readings)
        sent: list[CameraFrame] = []
        camera.add_frame_callback(sent.append)
        camera.start()
        try:
            self.play(body)
            time.sleep(2 * self.LATENCY)
        finally:
            camera.stop()
            camera.join(1.0)
        return sent

    def test_a_loop_s_first_frame_is_one_period_after_the_last_and_nothing_waiting_is_cleared(self) -> None:
        for start in (0.0, 0.8):                # both chunks; the second alone
            with self.subTest(start=start):
                write_in_out(self.recording, [start, 1.0])
                self.addCleanup(write_in_out, self.recording, [0.0, 1.0])
                self.make_player()
                stamps: list[float] = []
                self.player.add_frame_callback(lambda clip: stamps.append(clip.timestamp or 0.0))
                jumps: list[int] = []
                self.player.add_jump_callback(lambda: jumps.append(len(self.out)))
                loops: list[int] = []
                self.player.add_loop_callback(lambda: loops.append(len(self.out)))
                count: int = round(sum(self.COUNTS) * (1.0 - start))
                gone: list[float] = []

                def looped() -> None:
                    self.assertTrue(wait_for(lambda: len(self.out) >= 2 * count + 20, 15.0))
                    gone.extend(stamps)
                    time.sleep(2 * self.LATENCY)

                sent = self.replayed(looped)
                self.assertEqual(jumps, [0])
                self.assertGreaterEqual(len(loops), 3)
                for at in (count, 2 * count):
                    self.assertEqual(self.out[at], self.out[0])
                    self.assertAlmostEqual(stamps[at] - stamps[at - 1], 1.0 / FPS, places=3)
                self.assertEqual([t for t in gone if t not in {f.timestamp for f in sent}], [])

    def test_a_seek_is_a_jump(self) -> None:
        self.make_player()
        jumps: list[int] = []
        self.player.add_jump_callback(lambda: jumps.append(len(self.out)))

        def seek() -> None:
            self.assertTrue(wait_for(lambda: len(self.out) > 10, 10.0))
            self.player.settings.seek = 0.5
            self.assertTrue(wait_for(lambda: len(jumps) == 2 and len(self.out) > jumps[1], 10.0))

        self.play(seek)
        self.assertEqual(self.out[jumps[1]], (0, 68))

    def test_a_press_outside_the_markers_is_a_jump_and_the_play_from_the_in_marker_after_it(self) -> None:
        write_in_out(self.recording, [0.8, 1.0])
        self.addCleanup(write_in_out, self.recording, [0.0, 1.0])
        self.make_player()
        jumps: list[int] = []
        self.player.add_jump_callback(lambda: jumps.append(len(self.out)))

        def press() -> None:
            self.assertTrue(wait_for(lambda: len(self.out) > 3, 10.0))
            self.player.settings.seek = 0.1
            self.assertTrue(wait_for(lambda: len(jumps) == 3 and len(self.out) > jumps[2], 5.0))
            self.assertEqual(self.out[jumps[2]][0], 1)

        self.play(press)

    def test_a_chunk_whose_metadata_cannot_be_read_is_refused_and_skipped(self) -> None:
        self.make_player()

        def read(path: Path, cam_id: int = 0) -> ChunkMetadata:
            if path.name == '0_000.mkv':
                raise OSError('no access')
            return read_metadata(path, cam_id)

        with patch('modules.recording.player.chunk_readers.read_metadata', read), self.assertLogs('modules.recording.player', 'ERROR') as logs:
            self.play(lambda: self.assertTrue(wait_for(lambda: len(self.out) >= 10, 10.0)))
        self.assertEqual({chunk for chunk, _ in self.out}, {1})
        self.assertTrue([line for line in logs.output if 'plays nothing of chunk 0' in line and 'no access' in line])

    def test_a_chunk_that_fails_is_skipped(self) -> None:
        self.make_player()
        self.break_load(lambda path, _stream: path.endswith('0_000.mkv'))
        loops: list[int] = []
        self.player.add_loop_callback(lambda: loops.append(0))
        with self.assertLogs('modules.recording.player', 'ERROR') as logs:
            self.play(lambda: self.assertTrue(wait_for(lambda: len(self.out) >= self.COUNTS[1] + 5, 10.0)))
        second: list[tuple[int, int]] = [(1, frame) for frame in range(self.COUNTS[1])]
        self.assertEqual(self.out[:self.COUNTS[1] + 5], second + second[:5])      # played, and again after the skip
        self.assertTrue([line for line in logs.output if 'Chunk 0' in line and 'skipped' in line])

    def test_a_seek_into_a_chunk_that_fails_plays_the_next(self) -> None:
        self.make_player()
        broken: list[str] = []
        self.break_load(lambda path, _stream: any(path.endswith(name) for name in broken))

        def seek() -> None:
            self.assertTrue(wait_for(lambda: len(self.out) > 5, 10.0))
            broken.append('0_001.mkv')
            self.player.settings.seek = 0.9
            jumped: int = len(self.out)
            self.assertTrue(wait_for(lambda: len(self.out) > jumped + 10, 10.0))

        with self.assertLogs('modules.recording.player', 'ERROR'):
            self.play(seek)
        self.assertEqual([chunk for chunk, _ in self.out], [0] * len(self.out))

    def test_when_no_chunk_can_play_the_player_stops_and_says_so_once(self) -> None:
        self.make_player()
        self.break_load(lambda _path, _stream: True)
        with self.assertLogs('modules.recording.player', 'ERROR') as logs:
            self.play(lambda: self.assertTrue(wait_for(lambda: self.player.active_folder == '' and not self.player.closing)))
        self.assertEqual(len([line for line in logs.output if 'stops: none of its chunks' in line]), 1)
        self.assertEqual(self.out, [])


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class FailedTrackTest(unittest.TestCase):
    def test_a_track_that_fails_does_not_play_and_the_color_goes_on_without_it(self) -> None:
        def feed(rec: Recorder) -> None:
            for i in range(30):
                rec.submit_frame(cam_frame(0, 40, 100.0 + i / FPS))
                rec.submit_frame(depth_frame(3000, 100.0 + i / FPS, size=(160, 120)))
                time.sleep(0.003)

        def probe(path: str, stream: int = 0) -> video.StreamInfo:
            if stream == Track.DEPTH:
                raise RuntimeError('broken')
            return video.probe(path, stream)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [Track.VIDEO, Track.DEPTH], 1, feed)
            play = player(Path(folder), 1)
            play.settings.folder = recording.name
            kinds: list[FrameType] = []
            play.add_frame_callback(lambda clip: kinds.append(clip.kind))
            with patch('modules.video.stream.stream_reader.probe', probe), \
                    self.assertLogs('modules.recording.player', 'ERROR') as logs:
                play.start()
                try:
                    played: bool = wait_for(lambda: len(kinds) >= 20, 10.0)
                finally:
                    play.settings.stop = True
                    play.stop()
        self.assertTrue(played)
        self.assertEqual(set(kinds), {FrameType.VIDEO})
        self.assertTrue([line for line in logs.output if 'plays no DEPTH' in line])


def wait_for(condition: Callable[[], bool], seconds: float = 5.0) -> bool:
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


if __name__ == '__main__':
    unittest.main()
