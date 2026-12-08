"""`Player`'s panel readouts: the playhead and the chunk at the frame shown, two timed chunks beside each other, and
back to 0 at a stop; the tracks the folder holds, and the warning and the health of those it does not; a recording of
two chunks played."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import CameraFrame, FrameType, replay
from modules.recording import Capture, Captures, ChunkFiles, ChunkSettings, Picture, Player, PlayerSettings, Recorder, TrackHeader, read_captures
from modules.recording.player.play_clock import PlayClock
from modules.recording.player.recording_folder import FolderProbe, RecordingFolder, Timeline, write_in_out
from modules.recording.player.tests.test_frame_hand_over import FakeReaders
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, FPS, POSES, cam_frame, depth_frame, headers, player, \
    record
from modules.utils import Verdict


class ReadoutsTest(unittest.TestCase):
    def setUp(self) -> None:
        settings = PlayerSettings()
        settings.fps = 30.0
        self.player: Player = Player(settings, 1, DEPTH_CAMERA.headers)
        self.player.timeline = Timeline.of([30, 30], [0.0, 1.0])

    def show(self, chunk: int, frame_id: int) -> None:
        """Camera 0's frame of a chunk handed over, and the readouts updated at once."""
        for track in ('color', 'depth'):
            self.player.hand_over.submit_frame(0, track, Picture(np.zeros(2)), chunk, frame_id)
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
    def test_the_app_names_its_tracks_in_the_constructor_and_old_keys_are_ignored(self) -> None:
        settings = PlayerSettings()
        settings.update_from_dict({'tracks': ['VIDEO'], 'expected_tracks': ['VIDEO'], 'held_tracks': ['VIDEO'], 'folder': 'take'})
        settings.initialize()
        self.assertEqual(settings.folder, 'take')
        self.assertFalse({'tracks', 'expected_tracks', 'held_tracks'} & set(settings.to_dict()))
        self.assertEqual(Player(settings, 1, DEPTH_CAMERA.headers).needs, DEPTH_CAMERA.headers)


def held(needs: list[TrackHeader]) -> dict[str, TrackHeader]:
    return {header.name: header for header in needs}


class HeldTracksTest(unittest.TestCase):
    """The tracks the folder holds, probed on the player's thread when it opens; nothing is loaded."""

    def setUp(self) -> None:
        settings = PlayerSettings()
        settings.initialize()
        self.player: Player = Player(settings, 1, DEPTH_CAMERA.headers)
        self.player.folders = {'take': RecordingFolder('take', Path('no such folder'), 0)}
        for name in ('_load', '_finished_loading'):
            patcher = patch.object(Player, name, return_value=False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def wait_held(self, names: list[str]) -> None:
        deadline: float = time.perf_counter() + 2.0
        while sorted(self.player.held) != sorted(names) and time.perf_counter() < deadline:
            time.sleep(0.01)
        self.assertEqual(sorted(self.player.held), sorted(names))

    def test_none_before_a_folder_opens_its_tracks_once_it_does(self) -> None:
        tracks: dict[str, TrackHeader] = held(headers([DEPTH_CAMERA, POSES]))
        self.assertEqual(self.player.held, {})
        with patch.object(RecordingFolder, 'probe', return_value=FolderProbe([30], tracks)) as probe:
            self.player.start()
            try:
                self.player.settings.folder = 'take'
                self.wait_held(list(tracks))
                self.player.settings.stop = True
                PlayerSettings.start.fire(self.player.settings)
                self.wait_held(list(tracks))
            finally:
                self.player.stop()
            self.assertEqual(probe.call_count, 1)       # a start after a stop does not probe

    def test_a_folder_whose_chunks_cannot_be_read_holds_none(self) -> None:
        self.player.start()
        try:
            self.player.settings.folder = 'take'
            deadline: float = time.perf_counter() + 2.0
            while self.player.settings.health == Verdict.GREY and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            self.player.stop()
        self.assertEqual(self.player.held, {})
        self.assertEqual(self.player.settings.health, Verdict.GREEN)     # its chunks are compared as they load


class MissingTracksTest(unittest.TestCase):
    """A folder that opens names the app's tracks it does not hold: logged once per open, and in the health's reason."""

    def setUp(self) -> None:
        settings = PlayerSettings()
        settings.initialize()
        self.player: Player = Player(settings, 1, headers([DEPTH_CAMERA, POSES]))
        self.player.folders = {'take': RecordingFolder('take', Path('no such folder'), 0)}
        self.player.settings.folder = 'take'        # the player's thread does not run: the folder only names it

    def open(self, tracks: dict[str, TrackHeader]) -> None:
        with patch.object(RecordingFolder, 'probe', return_value=FolderProbe([30], tracks)):
            self.player._prepare_folder('take')

    def test_each_missing_track_is_logged_and_named_in_the_reason_each_time_it_opens(self) -> None:
        for _ in range(2):
            with self.assertLogs('modules.recording.player.player', 'WARNING') as logs:
                self.open(held(CAMERA.headers))
            self.assertEqual([r.getMessage() for r in logs.records],
                             ['take holds no depth track', 'take holds no confidence track', 'take holds no poses track'])
            self.assertEqual(self.player.settings.health, Verdict.AMBER)
            self.assertEqual(self.player.settings.reason,
                             'take holds no confidence track; take holds no depth track; take holds no poses track')

    def test_a_track_of_another_pixel_format_is_missing(self) -> None:
        tracks: dict[str, TrackHeader] = held(headers([DEPTH_CAMERA, POSES]))
        gray = tracks['depth']
        tracks['depth'] = TrackHeader(gray.name, gray.kind, gray.role, video.PixelFormat.GRAY, gray.fidelity)
        with self.assertLogs('modules.recording.player.player', 'WARNING') as logs:
            self.open(tracks)
        self.assertEqual([r.getMessage() for r in logs.records], ['take holds no depth track'])

    def test_a_folder_with_every_track_of_the_app_is_green(self) -> None:
        with self.assertNoLogs('modules.recording.player.player', 'WARNING'):
            self.open(held(headers([DEPTH_CAMERA, POSES])))
        self.assertEqual((self.player.settings.health, self.player.settings.reason), (Verdict.GREEN, ''))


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
        cls.recording = record(Path(cls.folder.name), [CAMERA], 1, cls.feed, chunks=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    @classmethod
    def feed(cls, rec: Recorder) -> None:
        for i in range(sum(cls.COUNTS)):
            if i == cls.COUNTS[0]:
                time.sleep(0.2)
                assert rec.chunk_settings is not None
                ChunkSettings.split.fire(rec.chunk_settings)
                wait_for(lambda: not rec.split_requested.is_set())
                time.sleep(0.2)
            frame = cam_frame(0, 40, 100.0 + i / FPS)
            rec.submit(CAMERA, replace(frame, arrival=frame.timestamp + cls.LATENCY))
            time.sleep(0.003)

    def make_player(self, back_buffer: float = 0.0) -> None:
        self.player: Player = player(Path(self.folder.name), 1, CAMERA.headers, back_buffer=back_buffer)
        self.player.settings.folder = self.recording.name
        self.out: list[tuple[int, int]] = []            # each capture gone out: (chunk, frame)
        self.player.add_capture_callback(self.on_capture)

    def on_capture(self, capture: Capture) -> None:
        self.out.append((capture.source_frame.chunk, capture.source_frame.number))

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

    def break_load(self, broken: Callable[[str], bool]) -> None:
        """The loads of the files `broken` says fail from here, as of a file that cannot be read."""
        def probe(path: str) -> video.StreamInfo:
            if broken(path):
                raise RuntimeError('broken')
            return video.probe(path)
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

    def test_a_chunk_change_and_a_loop_start_no_process_for_their_lines(self) -> None:
        self.make_player()
        with patch('modules.recording.chunk.run') as started:
            self.play(lambda: self.assertTrue(wait_for(lambda: len(self.out) >= len(self.whole()) + 100, 15.0)))
        self.assertEqual(self.out[:len(self.whole()) + 100], (self.whole() * 2)[:len(self.whole()) + 100])
        started.assert_not_called()

    def replayed(self, body: Callable[[], None]) -> list[CameraFrame]:
        """`body` while a replay camera plays the player's frames; those it sent."""
        settings = replay.ReplayCameraSettings()
        settings.initialize()
        camera = replay.Camera(self.player, CAMERA, None, settings, settings.sensor, settings.imu)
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
                self.player.add_capture_callback(lambda capture: stamps.append(capture.timestamp))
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

    def pause(self) -> int:
        """Pause once 20 frames have gone out; how many had when it held."""
        self.assertTrue(wait_for(lambda: len(self.out) > 20, 10.0))
        self.player.settings.pause = True
        time.sleep(0.3)
        return len(self.out)

    def test_a_pause_holds_and_play_goes_on_from_the_held_frame(self) -> None:
        self.make_player()
        held: list[int] = []

        def body() -> None:
            held.append(self.pause())
            time.sleep(0.5)
            self.assertEqual(len(self.out), held[0])
            self.player.settings.pause = False
            self.assertTrue(wait_for(lambda: len(self.out) > held[0] + 5, 10.0))

        self.play(body)
        chunk, frame = self.out[held[0] - 1]
        self.assertEqual(self.out[held[0]:held[0] + 5], [(chunk, frame + 1 + i) for i in range(5)])

    def test_a_paused_decoder_warns_of_no_stall(self) -> None:
        self.make_player()

        def body() -> None:
            self.pause()
            time.sleep(1.0)

        with patch('modules.video.stream.stream_reader.STALL_SECONDS', 0.2), \
                self.assertNoLogs('modules.video.stream.stream_reader', 'ERROR'):
            self.play(body)

    def test_a_step_and_a_paused_seek_show_one_capture_and_stay_paused(self) -> None:
        self.make_player()
        shown: list[tuple[int, int]] = []

        def show(press: Callable[[], None]) -> None:
            count: int = len(self.out)
            press()
            self.assertTrue(wait_for(lambda: len(self.out) > count, 10.0))
            time.sleep(0.3)
            self.assertEqual(len(self.out), count + 1)
            shown.append(self.out[-1])

        def body() -> None:
            held: int = self.pause()
            shown.append(self.out[held - 1])
            show(lambda: PlayerSettings.step.fire(self.player.settings))
            show(lambda: PlayerSettings.step_back.fire(self.player.settings))
            show(lambda: setattr(self.player.settings, 'seek_frame', 89))
            self.player.settings.seek_frame = -1
            show(lambda: PlayerSettings.step.fire(self.player.settings))       # into the second chunk
            count: int = len(self.out)
            self.player.settings.pause = False
            self.assertTrue(wait_for(lambda: len(self.out) > count + 2, 10.0))
            shown.append(self.out[count])

        self.play(body)
        chunk, frame = shown[0]
        self.assertEqual(shown[1:], [(chunk, frame + 1), (chunk, frame), (0, 89), (1, 0), (1, 1)])

    def test_a_step_back_inside_the_back_buffer_is_served_from_it_and_one_further_back_seeks(self) -> None:
        self.make_player(back_buffer=0.1)        # 12 frames at the test's 120 fps
        shown: list[tuple[int, int]] = []
        held: list[bool] = []           # whether a step's frame came with no readers playing: from the buffer

        def show(press: Callable[[], None]) -> None:
            count: int = len(self.out)
            press()
            self.assertTrue(wait_for(lambda: len(self.out) > count, 10.0))
            time.sleep(0.3)
            self.assertEqual(len(self.out), count + 1)
            shown.append(self.out[-1])
            held.append(self.player.playing is None)

        def body() -> None:
            first: int = self.pause()
            shown.append(self.out[first - 1])
            show(lambda: PlayerSettings.step_back.fire(self.player.settings))
            show(lambda: PlayerSettings.step_back.fire(self.player.settings))
            show(lambda: PlayerSettings.step.fire(self.player.settings))
            show(lambda: setattr(self.player.settings, 'seek_frame', 2))        # long out of the buffer
            self.player.settings.seek_frame = -1
            show(lambda: PlayerSettings.step_back.fire(self.player.settings))   # not held: a seek

        self.play(body)
        chunk, frame = shown[0]
        self.assertEqual(shown[1:], [(chunk, frame - 1), (chunk, frame - 2), (chunk, frame - 1), (0, 2), (0, 1)])
        self.assertEqual(held, [True, True, True, False, False])

    def test_a_step_while_playing_pauses(self) -> None:
        self.make_player()

        def body() -> None:
            self.assertTrue(wait_for(lambda: len(self.out) > 20, 10.0))
            PlayerSettings.step.fire(self.player.settings)
            self.assertTrue(wait_for(lambda: self.player.settings.pause, 2.0))
            time.sleep(0.5)
            count: int = len(self.out)
            time.sleep(0.5)
            self.assertEqual(len(self.out), count)

        self.play(body)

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

    def test_a_chunk_whose_captures_cannot_be_read_is_refused_and_skipped(self) -> None:
        self.make_player()

        def read(files: ChunkFiles) -> Captures:
            if files.chunk == 0:
                raise OSError('no access')
            return read_captures(files)

        with patch('modules.recording.player.chunk_readers.read_captures', read), self.assertLogs('modules.recording.player', 'ERROR') as logs:
            self.play(lambda: self.assertTrue(wait_for(lambda: len(self.out) >= 10, 10.0)))
        self.assertEqual({chunk for chunk, _ in self.out}, {1})
        self.assertTrue([line for line in logs.output if 'plays nothing of chunk 0' in line and 'no access' in line])

    def test_a_chunk_that_fails_is_skipped(self) -> None:
        self.make_player()
        self.break_load(lambda path: path.endswith('0_color_000.mp4'))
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
        self.break_load(lambda path: any(path.endswith(name) for name in broken))

        def seek() -> None:
            self.assertTrue(wait_for(lambda: len(self.out) > 5, 10.0))
            broken.append('0_color_001.mp4')
            self.player.settings.seek = 0.9
            jumped: int = len(self.out)
            self.assertTrue(wait_for(lambda: len(self.out) > jumped + 10, 10.0))

        with self.assertLogs('modules.recording.player', 'ERROR'):
            self.play(seek)
        self.assertEqual([chunk for chunk, _ in self.out], [0] * len(self.out))

    def test_when_no_chunk_can_play_the_player_stops_and_says_so_once(self) -> None:
        self.make_player()
        self.break_load(lambda _path: True)
        with self.assertLogs('modules.recording.player', 'ERROR') as logs:
            self.play(lambda: self.assertTrue(wait_for(lambda: self.player.active_folder == '' and not self.player.closing)))
        self.assertEqual(len([line for line in logs.output if 'stops: none of its chunks' in line]), 1)
        self.assertEqual(self.out, [])


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class FailedTrackTest(unittest.TestCase):
    def test_a_track_that_fails_does_not_play_and_the_color_goes_on_without_it(self) -> None:
        def feed(rec: Recorder) -> None:
            for i in range(30):
                rec.submit(DEPTH_CAMERA, cam_frame(0, 40, 100.0 + i / FPS))
                rec.submit(DEPTH_CAMERA, depth_frame(3000, 100.0 + i / FPS, size=(160, 120)))
                time.sleep(0.003)

        def probe(path: str) -> video.StreamInfo:
            if path.endswith('_depth_000.mp4'):
                raise RuntimeError('broken')
            return video.probe(path)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [DEPTH_CAMERA], 1, feed)
            play = player(Path(folder), 1)
            play.settings.folder = recording.name
            kinds: list[FrameType] = []
            play.add_capture_callback(lambda capture: kinds.extend(frame.kind for frame in DEPTH_CAMERA.decode(capture)))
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
        self.assertTrue([line for line in logs.output if 'plays no depth' in line])


def wait_for(condition: Callable[[], bool], seconds: float = 5.0) -> bool:
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


if __name__ == '__main__':
    unittest.main()
