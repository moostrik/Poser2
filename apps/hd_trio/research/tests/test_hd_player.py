"""HD player without its window: a converted recording played through the recording player, its cameras composed
under the top row and above the readout and the timeline, pause and step landing on a frame, a checkbox hiding its
track, and each track drawn where its rows say."""

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from apps.hd_trio.research.convert_recording import convert
from apps.hd_trio.research.hd_player import OPEN, PLAY_PAUSE, READOUT_HEIGHT, STEP, STEP_BACK, TIMELINE_HEIGHT, TOP_HEIGHT, HdPlayer, \
    LastRecording, Recording, draw_mask, draw_players, draw_pose, draw_tracklets, line_text
from apps.hd_trio.research.tests.test_convert_recording import make_clip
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
        target = convert(source, Path(self.root.name) / 'work')
        assert target is not None
        self.target: Path = target
        self.last = LastRecording(Path(self.root.name) / 'app data' / 'last_recording.txt')
        self.player = HdPlayer(96, Hardware.CPU, self.last)
        self.addCleanup(self.player.close)

    def test_without_a_recording_the_window_holds_the_open_button(self) -> None:
        image = self.player.compose()
        self.assertEqual(image.shape, (TOP_HEIGHT + 96, 3 * 96, 3))
        self.assertEqual([control.name for control in self.player._controls], [OPEN])

    def test_a_converted_recording_plays_its_cameras_side_by_side(self) -> None:
        recording = Recording(self.target)
        self.assertEqual((recording.cam_ids, recording.places, recording.estimated), ([0, 1], 40, True))
        self.assertTrue(self.player.open(self.target))
        self.assertTrue(wait_for(lambda: len(self.player._captures) == 2))
        image = self.player.compose()
        self.assertEqual(image.shape, (TOP_HEIGHT + 96 + READOUT_HEIGHT + TIMELINE_HEIGHT, 2 * 128, 3))     # 64 x 48 clips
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
        draw_tracklets(image, [{'id': '3', 'x': '0.1', 'y': '0.1', 'width': '0.3', 'height': '0.3', 'track_id': ''}])
        self.assertGreater(int(image[10, 10:40].max()), 0)
        draw_players(image, [{'slot': '0', 'track_id': '3', 'x': '0.5', 'y': '0.5', 'width': '0.4', 'height': '0.4'}])
        self.assertGreater(int(image[90, 50:90].max()), 0)

    def test_an_unknown_line_track_is_written_out(self) -> None:
        self.assertEqual(line_text('eeg', [{'alpha': '0.5', 'beta': '1'}]), ['eeg: alpha=0.5  beta=1'])
        self.assertEqual(line_text('eeg', []), ['eeg: -'])


if __name__ == '__main__':
    unittest.main()
