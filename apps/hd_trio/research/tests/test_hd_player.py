"""HD player without its window: a decoder's frames in any order of asking, a converted recording opened, its cameras
matched by time, its places composed after a seek, and a pose and a mask drawn where their rows say."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from apps.hd_trio.research.convert_recording import convert
from apps.hd_trio.research.hd_player import BAR_HEIGHT, Decoder, HdPlayer, Recording, draw_mask, draw_pose
from apps.hd_trio.research.tests.test_convert_recording import make_clip
from modules.video import available


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class DecoderTest(unittest.TestCase):
    def test_frames_asked_in_any_order_are_the_frames_read_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'clip.mp4'
            make_clip(path, 90)
            capture = cv2.VideoCapture(str(path))
            frames: list[np.ndarray] = []
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                frames.append(image)
            capture.release()
            decoder = Decoder(path)
            try:
                self.assertEqual(decoder.count, len(frames))
                for number in (0, 1, 2, 5, 6, 40, 89, 3, 70, 71, 71, 10):      # on, a skip, past SKIP_LIMIT, back
                    image = decoder.frame(number)
                    assert image is not None
                    np.testing.assert_array_equal(image, frames[number], f'frame {number}')
                self.assertIsNone(decoder.frame(len(frames)))
            finally:
                decoder.release()


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class HdPlayerTest(unittest.TestCase):
    def test_a_converted_recording_plays_its_cameras_side_by_side(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'take'
            source.mkdir()
            for cam_id, frames in ((0, 12), (1, 11)):
                make_clip(source / f'{cam_id}_C_000.mp4', frames)
            target = convert(source, Path(root) / 'work')
            assert target is not None
            recording = Recording(target)
            try:
                self.assertEqual((len(recording.cameras), recording.places, recording.estimated), (2, 12, True))
                self.assertEqual(recording.cameras[1].nearest(float(recording.cameras[0].timestamps[11])), 10)
                player = HdPlayer(96)
                player.recording = recording
                for place in (5, 2, 3, 11):
                    player.seek(place)
                    image = player.compose()
                    self.assertEqual(image.shape, (BAR_HEIGHT + 96, 2 * 128, 3))     # 64 x 48 clips at 96 px high
                    self.assertGreater(int(image[BAR_HEIGHT:].max()), 0)
            finally:
                recording.release()


class DrawTest(unittest.TestCase):
    def test_a_pose_is_drawn_in_its_box(self) -> None:
        image = np.zeros((100, 100, 3), np.uint8)
        row = {'box_x': '0.5', 'box_y': '0.0', 'box_width': '0.5', 'box_height': '1.0',
               'left_shoulder_x': '0.2', 'left_shoulder_y': '0.3', 'left_shoulder_score': '0.9',
               'left_elbow_x': '0.2', 'left_elbow_y': '0.6', 'left_elbow_score': '0.9', 'nose_x': '', 'nose_y': '', 'nose_score': ''}
        draw_pose(image, row)
        self.assertTrue(image[:, :50].max() == 0 and image[30:60, 55:65].max() > 0)

    def test_a_mask_tints_its_box_only(self) -> None:
        image = np.zeros((100, 100, 3), np.uint8)
        tiles = np.full((40, 30), 255, np.uint8)
        draw_mask(image, tiles, [{'tile': '0', 'track_id': '0', 'box_x_px': '10', 'box_y_px': '20', 'box_width_px': '30',
                                  'box_height_px': '40'}], 30)
        self.assertGreater(int(image[20:60, 10:40].min()), 0)
        self.assertEqual(int(image[:20].max()) + int(image[60:].max()), 0)


if __name__ == '__main__':
    unittest.main()
