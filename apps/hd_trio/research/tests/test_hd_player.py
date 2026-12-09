"""HD player without its window: a converted recording played through the recording player, its cameras composed
under the top row and above the readout and the timeline, pause and step landing on a frame, a checkbox hiding its
track, and each track drawn where its rows say."""

import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from apps.hd_trio.scripts import version_1
from apps.hd_trio.research.hd_player import HELP, OPEN, PLAY_PAUSE, READOUT_HEIGHT, STEP, STEP_BACK, TEXT_LINE, TIMELINE_HEIGHT, TOP_HEIGHT, HdPlayer, \
    LastRecording, Recording, draw_mask, draw_players, draw_pose, draw_tracklets, line_text
from modules.recording import write_folder
from modules.recording.tests.test_converter import make_clip
from modules.video import Hardware, available


def wait_for(condition, seconds: float = 10.0) -> bool:
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class HdPlayerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)     # a stopped decoder holds its file a moment
        self.addCleanup(self.root.cleanup)
        source = Path(self.root.name) / 'take'
        source.mkdir()
        for cam_id, frames in ((0, 40), (1, 39)):
            make_clip(source / f'{cam_id}_C_000.mp4', frames)
        self.target: Path = write_folder(Path(self.root.name) / 'work' / 'take', lambda part: version_1.convert(source, part))
        self.last = LastRecording(Path(self.root.name) / 'app data' / 'last_recording.txt')
        self.player = HdPlayer(96, Hardware.CPU, self.last)
        self.addCleanup(self.player.close)

    def test_without_a_recording_the_window_holds_the_open_button(self) -> None:
        image = self.player.compose()
        self.assertEqual(image.shape, (TOP_HEIGHT + 96, 3 * 96, 3))
        self.assertEqual([control.name for control in self.player._controls], [OPEN, HELP])

    def test_a_converted_recording_plays_its_cameras_side_by_side(self) -> None:
        recording = Recording(self.target)
        self.assertEqual((recording.cam_ids, recording.places, recording.estimated), ([0, 1], 40, True))
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        image = self.player.compose()
        under = 2 * TEXT_LINE + 6                                   # the imu and sensor tracks, written out
        self.assertEqual(image.shape, (TOP_HEIGHT + 96 + under + READOUT_HEIGHT + TIMELINE_HEIGHT, 2 * 128, 3))     # 64 x 48 clips
        self.assertGreater(int(image[TOP_HEIGHT:TOP_HEIGHT + 96].max()), 0)

    def test_pause_and_step_land_on_a_frame_of_every_camera(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        self.player.toggle()
        time.sleep(0.3)
        self.player.compose()
        held: int = self.player.place
        self.player.step(1)
        self.assertTrue(wait_for(lambda: self.player._captures[0].source_frame.number == held + 1))
        time.sleep(0.2)
        self.player.compose()
        self.assertEqual(self.player.place, held + 1)
        self.player.seek(5)
        self.assertTrue(wait_for(lambda: {c.source_frame.number for c in self.player._captures.values()} <= {4, 5, 6}
                                 and self.player._captures[0].source_frame.number == 5))

    def test_each_transport_button_does_what_its_key_does(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        self.player.compose()

        def press(name: str) -> None:
            button = next(control for control in self.player._controls if control.name == name)
            self.player.click((button.x0 + button.x1) // 2, (button.y0 + button.y1) // 2)

        press(PLAY_PAUSE)
        self.assertTrue(self.player.paused)
        time.sleep(0.3)
        self.player.compose()
        held: int = self.player.place
        press(STEP)
        self.assertTrue(wait_for(lambda: self.player._captures[0].source_frame.number == held + 1))
        press(STEP_BACK)
        self.assertTrue(wait_for(lambda: self.player._captures[0].source_frame.number == held))
        self.player.compose()
        press(PLAY_PAUSE)
        self.assertFalse(self.player.paused)

    def test_a_checkbox_click_hides_its_track(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.player.compose()
        box = next(control for control in self.player._controls if control.name == 'color')
        self.player.click(box.x0 + 2, box.y0 + 10)
        self.assertFalse(self.player.shown['color'])
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        image = self.player.compose()
        self.assertEqual(int(image[TOP_HEIGHT + 30:TOP_HEIGHT + 96].max()), 0)     # below the camera's label


    def test_i_and_o_set_the_markers_around_the_frame_shown_and_shift_goes_to_them(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        self.player.toggle()
        self.player.seek(10)
        self.player.key(ord('i'))
        self.player.seek(29)
        self.player.key(ord('o'))
        self.assertEqual(self.player.settings.in_out, [10 / 40, 30 / 40])      # out after the frame shown: 29 plays
        self.assertEqual(self.player.markers(), (10, 30))
        self.player.key(ord('I'))
        self.assertEqual(self.player.place, 10)
        self.player.key(ord('O'))
        self.assertEqual(self.player.place, 29)
        self.player.seek(35)
        self.player.key(ord('i'))                                             # in past the out marker: the out goes
        self.assertEqual(self.player.markers(), (35, 40))
        self.assertFalse((self.target / 'in_out.json').exists())

    def test_the_out_marker_set_while_playing_loops_back_to_in_at_once(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        self.player.toggle()
        self.player.seek(5)
        self.player.key(ord('i'))
        self.player.seek(20)
        self.player.toggle()                                                  # playing
        time.sleep(0.2)
        self.player.compose()
        self.player.key(ord('o'))
        _, end = self.player.markers()
        self.assertTrue(wait_for(lambda: self.player._captures[0].source_frame.number < 10), 'not back at in')
        time.sleep(0.5)
        self.assertLess(self.player._captures[0].source_frame.number, end)

    def test_a_marker_dragged_to_the_end_is_undone(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        self.player.toggle()
        self.player.seek(10)
        self.player.key(ord('i'))
        image = self.player.compose()
        top, _, left, _ = self.player._timeline
        self.assertTrue(self.player.markers_set())
        x: int = self.player._x_of(10)
        self.player._on_mouse(cv2.EVENT_LBUTTONDOWN, x, top + 5, 0, None)
        self.assertEqual(self.player._handle, 0)
        self.player._on_mouse(cv2.EVENT_MOUSEMOVE, left - 20, top + 5, 0, None)
        self.player._on_mouse(cv2.EVENT_LBUTTONUP, left - 20, top + 5, 0, None)
        self.assertEqual(self.player.markers(), (0, 40))
        self.assertFalse(self.player.markers_set())
        self.assertEqual(image.ndim, 3)

    def test_only_the_commands_keys_act_and_numbers_toggle_the_tracks_in_order(self) -> None:
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        tracks: list[str] = self.player.recording.tracks if self.player.recording is not None else []
        self.player.key(ord(str(len(tracks))))
        self.assertFalse(self.player.shown[tracks[-1]])
        self.assertTrue(all(self.player.shown[track] for track in tracks[:-1]))
        self.player.key(ord(str(len(tracks))))
        self.player.key(ord(str(len(tracks) + 1)))                            # no track of that number
        self.assertTrue(all(self.player.shown.values()))
        self.player.key(ord('?'))
        self.assertTrue(self.player.help)
        before = (dict(self.player.shown), self.player.settings.in_out if self.player.settings else None,
                  self.player.paused, self.player.help)
        for key in (ord('q'), 27, ord('h'), ord(','), ord('.'), ord('['), ord(']'), ord('x'), ord('Q'), ord('S')):
            self.player.key(key)
        self.assertFalse(self.player._open_asked)
        self.assertEqual((dict(self.player.shown), self.player.settings.in_out if self.player.settings else None,
                          self.player.paused, self.player.help), before)
        with_help = self.player.compose()
        self.player.key(ord('?'))
        self.assertFalse(np.array_equal(with_help, self.player.compose()))

    def test_an_opened_recording_is_where_the_next_dialog_starts(self) -> None:
        self.assertIsNone(self.last.start())
        self.assertTrue(self.player.open(self.target))
        self.assertEqual(LastRecording(self.last.file).start(), self.target.resolve().parent)


class LastRecordingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.last = LastRecording(Path(self.root.name) / 'HD player' / 'last_recording.txt')

    def test_a_missing_file_starts_the_dialog_as_before(self) -> None:
        self.assertIsNone(self.last.start())

    def test_a_remembered_recording_starts_the_dialog_in_its_version_folder(self) -> None:
        recording = Path(self.root.name) / 'v4' / 'UMU261206-1420'
        recording.mkdir(parents=True)
        self.last.remember(recording)
        self.assertEqual(LastRecording(self.last.file).start(), recording.resolve().parent)

    def test_a_folder_that_is_gone_starts_the_dialog_as_before(self) -> None:
        self.last.remember(Path(self.root.name) / 'gone' / 'UMU261206-1420')
        self.assertIsNone(self.last.start())

    def test_the_remembered_recording_opens_at_start(self) -> None:
        recording = Path(self.root.name) / 'v4' / 'UMU261206-1420'
        recording.mkdir(parents=True)
        self.last.remember(recording)
        self.assertEqual(LastRecording(self.last.file).recording(), recording.resolve())

    def test_no_recording_opens_at_start_when_none_is_kept_or_it_is_gone(self) -> None:
        self.assertIsNone(self.last.recording())
        recording = Path(self.root.name) / 'v4' / 'UMU261206-1420'
        recording.mkdir(parents=True)
        self.last.remember(recording)
        recording.rmdir()
        self.assertIsNone(self.last.recording())


class DrawTest(unittest.TestCase):
    def test_a_pose_is_drawn_in_its_box(self) -> None:
        image = np.zeros((100, 100, 3), np.uint8)
        row = {'box_x': '0.5', 'box_y': '0.0', 'box_width': '0.5', 'box_height': '1.0',
               'left_shoulder_x': '0.2', 'left_shoulder_y': '0.3', 'left_shoulder_score': '0.9',
               'left_elbow_x': '0.2', 'left_elbow_y': '0.6', 'left_elbow_score': '0.9', 'nose_x': '', 'nose_y': '', 'nose_score': ''}
        draw_pose(image, row)
        self.assertTrue(image[:, :50].max() == 0 and image[30:60, 55:65].max() > 0)

    def test_a_mask_tints_its_box_only_at_the_drawn_scale(self) -> None:
        image = np.zeros((100, 100, 3), np.uint8)
        tiles = np.full((40, 30), 255, np.uint8)
        draw_mask(image, tiles, [{'tile': '0', 'track_id': '0', 'box_x_px': '20', 'box_y_px': '40', 'box_width_px': '60',
                                  'box_height_px': '80'}], 30, 0.5)
        self.assertGreater(int(image[20:60, 10:40].min()), 0)
        self.assertEqual(int(image[:20].max()) + int(image[60:].max()), 0)

    def test_tracklets_and_players_are_boxed(self) -> None:
        image = np.zeros((100, 100, 3), np.uint8)
        draw_tracklets(image, [{'id': '3', 'box_x': '0.1', 'box_y': '0.1', 'box_width': '0.3', 'box_height': '0.3', 'track_id': ''}])
        self.assertGreater(int(image[10, 10:40].max()), 0)
        draw_players(image, [{'slot': '0', 'track_id': '3', 'box_x': '0.5', 'box_y': '0.5', 'box_width': '0.4', 'box_height': '0.4'}])
        self.assertGreater(int(image[90, 50:90].max()), 0)

    def test_an_unknown_line_track_is_written_out(self) -> None:
        self.assertEqual(line_text('eeg', [{'alpha': '0.5', 'beta': '1'}]), ['eeg: alpha=0.5  beta=1'])
        self.assertEqual(line_text('eeg', []), ['eeg: -'])


if __name__ == '__main__':
    unittest.main()
