"""A pose leaves the crop step stamped with the capture time of the image it was cut from. Runs on a CUDA install."""

import unittest

import numpy as np
import torch

from modules.camera import CameraFrame, FrameType
from modules.perception import CropExtractor, PoseDetectorSettings, ImageSnapshot, SerialUploader, SerialUploaderSettings, crop
from modules.pose import BBox, Frame, FrameDict
from modules.utils import Rect


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class CropStampTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = SerialUploader(SerialUploaderSettings())
        self.snapshots: list[ImageSnapshot] = []
        self.uploader.add_snapshot_callback(self.snapshots.append)
        self.settings = PoseDetectorSettings(padding=0.0)
        self.settings.initialize()
        self.extractor = CropExtractor((self.settings, 384, 512, None), max_players=4)
        self.results: list[FrameDict] = []
        self.extractor.add_image_callback(lambda poses, crops: self.results.append(poses))

    def test_the_uploader_hands_on_each_image_with_its_capture_time(self) -> None:
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 12.5, straightened=True))
        images, timestamps, _ = self.snapshots[-1]
        self.assertEqual(set(images), {0})
        self.assertEqual(timestamps, {0: 12.5})

    def test_a_pose_takes_the_time_of_the_image_it_is_cropped_from(self) -> None:
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 12.5, straightened=True))
        images, timestamps, ready = self.snapshots[-1]
        pose = Frame(track_id=0, cam_id=0, timestamp=12.4833, features={BBox: BBox.from_rect(Rect(0.25, 0.25, 0.5, 0.5))})
        self.extractor.process({0: pose}, (images, timestamps, ready))
        self.assertEqual(self.results[0][0].timestamp, 12.5)

    def test_without_crops_it_hands_on_nothing_and_takes_no_callback(self) -> None:
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 12.5, straightened=True))
        pose = Frame(track_id=0, cam_id=0, timestamp=12.5, features={BBox: BBox.from_rect(Rect(0.25, 0.25, 0.5, 0.5))})
        extractor = CropExtractor(max_players=4)
        extractor.process({0: pose}, self.snapshots[-1], {0: 12.0})
        with self.assertRaisesRegex(ValueError, 'no crops'):
            extractor.add_image_callback(lambda poses, crops: self.results.append(poses))
        self.assertEqual(self.results, [])

    def test_the_crops_are_queued_with_the_event_their_readers_wait_on(self) -> None:
        crops: list = []
        self.extractor.add_image_callback(lambda poses, images: crops.append(images))
        image = np.zeros((48, 64, 3), np.uint8)
        image[:, 16:48] = 255                                    # white in the middle half of each row
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, image, 1.0, straightened=True))
        images, timestamps, ready = self.snapshots[-1]
        pose = Frame(track_id=0, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.25, 0.0, 0.5, 1.0))})
        self.extractor.process({0: pose}, (images, timestamps, ready))
        cut = crops[0][0]
        self.assertIsNotNone(cut.ready)
        reader = torch.cuda.Stream()
        reader.wait_event(cut.ready)
        with torch.cuda.stream(reader):
            middle = float(cut.crop[:, cut.crop.shape[1] // 2, cut.crop.shape[2] // 2].float().mean())
        self.assertAlmostEqual(middle, 1.0, places=2)


if __name__ == '__main__':
    unittest.main()
