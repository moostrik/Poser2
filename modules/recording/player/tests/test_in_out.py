"""The in and out markers: the file a recording keeps them in, and on a real chunk what dragging one
does to playback."""

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from modules import video
from modules.camera import FrameType
from modules.recording import Capture, Player, PlayerSettings, Recorder, RecorderSettings
from modules.recording.player.recording_folder import IN_OUT_FILE, read_in_out, write_in_out
from modules.recording.recorder import RecState
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, IGPU_RECORDS, depth_frame, files, stream_packets, video_frame


class MarkerFileTest(unittest.TestCase):
    def test_a_recording_without_a_file_plays_in_full(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(read_in_out(Path(folder)), [0.0, 1.0])

    def test_markers_survive_a_save(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            write_in_out(Path(folder), [0.25, 0.75])
            self.assertEqual(read_in_out(Path(folder)), [0.25, 0.75])

    def test_a_damaged_file_plays_in_full_and_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / IN_OUT_FILE).write_text('{"in": 0.2', encoding='utf-8')
            with self.assertLogs('modules.recording.player.recording_folder', level='ERROR'):
                self.assertEqual(read_in_out(Path(folder)), [0.0, 1.0])


STRIPE: int = 8         # px, the width of a color frame's stripe: frame i's starts at column 8 i


def color_frame(image: np.ndarray) -> int:
    """The frame a decoded color image is, by the place of its stripe."""
    return int(np.argmax(image.reshape(image.shape[0], image.shape[1], -1).mean(axis=(0, 2)))) // STRIPE


def record(root: Path, count: int) -> Path:
    """A recording of `count` frames, one chunk, with keyframes apart as the settings files record them. Both
    streams tell the frame: the color by the place of its bright stripe (`color_frame`), the depth as 1000 + 30 per
    frame."""
    settings = RecorderSettings()
    settings.video_encoder = video.Hardware.iGPU
    settings.temp_path = str(root / 'temp')
    settings.output_path = 'recordings'
    settings.fps = 60.0
    settings.keyframe_interval = 30
    rec = Recorder(settings, 1, [DEPTH_CAMERA], str(root))
    rec.start()
    rec.settings.start = True
    deadline: float = time.perf_counter() + 10.0
    while rec._get_state() != RecState.REC and time.perf_counter() < deadline:
        time.sleep(0.01)
    for i in range(count):
        color = video_frame(i, i / 30.0)       # captured at 30 fps: it plays at that rate
        image = np.full_like(color.image, 40)
        image[:, STRIPE * i:STRIPE * (i + 1)] = 200
        rec.submit(DEPTH_CAMERA, replace(color, image=image))
        rec.submit(DEPTH_CAMERA, depth_frame(1000 + i * 30, i / 30.0))
        time.sleep(0.002)
    rec.settings.stop = True
    while rec._get_state() != RecState.IDLE and time.perf_counter() < deadline + 10.0:
        time.sleep(0.01)
    rec.stop()
    return next((root / 'recordings').iterdir())


def make_player(root: Path, recording: Path) -> Player:
    settings = PlayerSettings()
    settings.video_decoder = video.Hardware.iGPU
    settings.video_path = 'recordings'
    settings.fps = 30.0
    settings.folder = recording.name
    return Player(settings, 1, DEPTH_CAMERA.headers, str(root))


def wait_for(condition, seconds: float = 10.0) -> bool:
    deadline: float = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
class PlaybackTest(unittest.TestCase):
    """One recording, played at 30 fps so a test can act in the middle of it."""
    COUNT: int = 90

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)    # a stopped decoder holds its file for a moment
        cls.root = Path(cls.folder.name)
        cls.recording = record(cls.root, cls.COUNT)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def setUp(self) -> None:
        (self.recording / IN_OUT_FILE).unlink(missing_ok=True)
        self.depths: list[int] = []
        self.colors: list[int] = []
        self.player: Player = make_player(self.root, self.recording)

        def on_capture(capture: Capture) -> None:
            for frame in DEPTH_CAMERA.decode(capture):
                if frame.kind == FrameType.DEPTH:
                    self.depths.append(round((int(np.median(frame.image)) - 1000) / 30))
                else:
                    self.colors.append(color_frame(frame.image))
        self.player.add_capture_callback(on_capture)

    def tearDown(self) -> None:
        if self.player.is_alive():
            self.player.stop()

    def scrub_to(self, frame: int) -> None:
        """Drag a marker to a frame, and wait for that frame to arrive."""
        self.player.settings.scrub = frame / self.COUNT
        self.assertTrue(wait_for(lambda: self.depths and self.depths[-1] == frame), f'frame {frame}, last {self.depths[-1:]}')

    def test_a_seek_lands_on_the_same_frame_in_every_track(self) -> None:
        """Each track is its own file, seeked on its own: a seek between keyframes lands on the frame asked for in the
        color and the depth alike, each track's frames stored in display order (the encoder calls its forward-only
        frames B as well, so the type says nothing)."""
        chunk = files(self.recording)
        for track in ('color', 'depth'):
            stamps: list[int] = [pts for pts, _key in stream_packets(chunk.picture(track))]
            self.assertEqual(len(stamps), self.COUNT)
            self.assertEqual(stamps, sorted(stamps))
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        for frame in (44, 17, 73):          # none on a keyframe, 30 apart
            self.scrub_to(frame)
            self.assertEqual(self.colors[-1], frame, f"colors {self.colors[-8:]} depths {self.depths[-8:]}")

    def test_markers_come_back_on_load_and_the_seek_finds_in(self) -> None:
        write_in_out(self.recording, [0.5, 1.0])
        self.player.start()
        self.assertTrue(wait_for(lambda: self.depths))
        self.assertEqual(self.player.settings.in_out, [0.5, 1.0])
        self.assertEqual(self.depths[0], self.COUNT // 2)

    def test_without_keep_markers_the_file_is_neither_read_nor_written(self) -> None:
        write_in_out(self.recording, [0.5, 1.0])
        self.player.settings.keep_markers = False
        self.player.start()
        self.assertTrue(wait_for(lambda: self.depths))
        self.assertEqual(self.player.settings.in_out, [0.0, 1.0])
        self.assertEqual(self.depths[0], 0)
        self.player.settings.in_out = [0.25, 0.75]
        self.assertEqual(read_in_out(self.recording), [0.5, 1.0])

    def test_an_out_marker_set_behind_the_playhead_loops_to_in_at_once(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: self.depths and self.depths[-1] >= 45))
        self.player.settings.in_out = [10 / self.COUNT, 40 / self.COUNT]
        self.assertTrue(wait_for(lambda: 10 <= self.depths[-1] < 15, 2.0), f'last {self.depths[-1:]}')

    def test_a_drag_pauses_on_the_marker_with_both_streams_of_that_frame(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        for frame in (60, 23, 71):
            self.scrub_to(frame)
            self.assertLess(abs(self.colors[-1] - frame), 4)
        arrived: int = len(self.depths)
        time.sleep(0.4)
        self.assertEqual(len(self.depths), arrived)     # one frame each: no playback while paused

    def test_a_drag_keeps_only_the_newest_position(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        arrived: int = len(self.depths)
        for frame in range(10, 40):
            self.player.settings.scrub = frame / self.COUNT
        self.assertTrue(wait_for(lambda: self.depths[-1] == 39))
        self.assertLess(len(self.depths) - arrived, 25)

    def test_letting_go_plays_from_in(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        self.scrub_to(60)
        self.player.settings.in_out = [1 / 3, 1.0]
        self.player.settings.scrub = -1.0
        self.assertTrue(wait_for(lambda: self.depths[-1] < 60 or self.player.get_current_chunk() < 0, 3.0))
        self.assertTrue(wait_for(lambda: 30 <= self.depths[-1] < 40))
        self.assertEqual(read_in_out(self.recording), [1 / 3, 1.0])

    def test_a_loop_is_told_on_start_and_each_wrap_but_not_on_a_drag(self) -> None:
        loops: list[int] = []
        self.player.add_loop_callback(lambda: loops.append(len(self.depths)))
        write_in_out(self.recording, [0.0, 1 / 3])        # 30 frames: a loop each second
        self.player.start()
        self.assertTrue(wait_for(lambda: len(loops) >= 2, 5.0))
        self.assertEqual(loops[0], 0)
        self.scrub_to(20)
        told: int = len(loops)
        for frame in (5, 25):
            self.scrub_to(frame)
        self.assertEqual(len(loops), told)
        self.player.settings.scrub = -1.0
        self.assertTrue(wait_for(lambda: len(loops) > told))

    def seek_to(self, frame: int) -> None:
        """Press the bar at a frame, as the timeline does, and wait for that frame to arrive."""
        arrived: int = len(self.depths)
        self.player.settings.seek = frame / self.COUNT
        self.player.settings.seek = -1.0
        self.assertTrue(wait_for(lambda: frame in self.depths[arrived:]), f'frame {frame}, last {self.depths[-1:]}')

    def test_pressing_the_bar_plays_on_from_there_and_leaves_the_markers(self) -> None:
        write_in_out(self.recording, [1 / 9, 8 / 9])
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        arrived: int = len(self.depths)
        self.seek_to(50)
        self.assertTrue(wait_for(lambda: 55 <= self.depths[-1] < 80))      # plays on, in step
        self.assertLess(abs(self.colors[-1] - self.depths[-1]), 4)
        played: list[int] = self.depths[arrived:]
        self.assertEqual(played[played.index(50):], list(range(50, played[-1] + 1)))
        self.assertEqual(self.player.settings.in_out, [1 / 9, 8 / 9])
        self.assertEqual(read_in_out(self.recording), [1 / 9, 8 / 9])

    def test_a_track_the_app_does_not_name_does_not_play(self) -> None:
        self.player.needs = list(CAMERA.headers)      # as low_flow names them: no depth
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.colors) > 10))
        self.assertEqual(self.depths, [])
        self.assertIn('depth', self.player.held)

    def test_pressing_the_bar_is_no_loop_but_the_wrap_after_it_is(self) -> None:
        loops: list[int] = []
        self.player.add_loop_callback(lambda: loops.append(len(self.depths)))
        write_in_out(self.recording, [0.0, 1 / 3])
        self.player.start()
        self.assertTrue(wait_for(lambda: len(loops) >= 1 and len(self.depths) > 3))
        told: int = len(loops)
        self.seek_to(5)
        self.assertEqual(len(loops), told)
        self.assertTrue(wait_for(lambda: len(loops) > told, 3.0))
        self.assertTrue(wait_for(lambda: self.depths[-1] < 5))

    def test_pressing_outside_the_markers_shows_the_place_and_plays_from_in(self) -> None:
        write_in_out(self.recording, [1 / 3, 2 / 3])
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        for frame in (80, 5):
            self.seek_to(frame)
            arrived: int = len(self.depths)
            self.assertTrue(wait_for(lambda: len(self.depths) > arrived + 2 and 30 <= self.depths[-1] < 60, 3.0), f'after {frame}, last {self.depths[-1:]}')
        self.assertEqual(self.player.settings.in_out, [1 / 3, 2 / 3])

    def test_pressing_the_same_place_twice_goes_there_twice(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: len(self.depths) > 5))
        self.seek_to(40)
        self.assertTrue(wait_for(lambda: self.depths[-1] > 44))
        self.seek_to(40)

    def test_nothing_playing_no_press(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: self.depths))
        self.player.settings.stop = True
        self.assertTrue(wait_for(lambda: self.player.active_folder == ''))
        self.player.settings.seek = 0.5
        self.assertEqual(self.player.seek_target, 0.0)

    def test_nothing_playing_nothing_paused(self) -> None:
        self.player.start()
        self.assertTrue(wait_for(lambda: self.depths))
        self.player.settings.stop = True
        self.assertTrue(wait_for(lambda: self.player.active_folder == ''))
        self.player.settings.scrub = 0.5
        self.assertEqual(self.player.scrub_target, -1.0)


if __name__ == '__main__':
    unittest.main()
