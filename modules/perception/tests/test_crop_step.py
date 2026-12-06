"""The crop step with the pose model behind it: the crops cut from exactly the images it is handed, never a newer
upload, at every size from the same images and boxes, each size at its interval, every set handed on with every
camera's time, an image that is None or a box that is NaN cut from nothing, the finished crops written; a pose stamped
with the capture time of the image it was cut from. Runs on a CUDA install."""

import unittest

import numpy as np
import torch

from modules.camera import CameraFrame, FrameType
from modules.perception import Crop, CropStep, PoseDetectorSettings, ImageSnapshot, SerialUploader, crop
from modules.perception.tests.wait import FailingStream
from modules.pose import BBox, Frame, FrameDict, PointLandmark, Points2D
from modules.utils import Rect


class EveryOther:
    """A model whose turn is every other set."""
    max_batch: int = 4

    def is_due(self, index: int) -> bool:
        return index % 2 == 0


class Batch:
    """A model whose turn is every set, `max_batch` players at most."""

    def __init__(self, max_batch: int) -> None:
        self.max_batch: int = max_batch

    def is_due(self, index: int) -> bool:
        return True


def crop_of(width: int = 192, height: int = 256, model: EveryOther | Batch | None = None) -> Crop:
    """One crop: its settings, its size and its model."""
    settings = PoseDetectorSettings(padding=0.0)
    settings.initialize()
    return Crop(settings, width, height, model)


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class CropStepTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = SerialUploader()
        self.snapshots: list[ImageSnapshot] = []
        self.uploader.add_snapshot_callback(self.snapshots.append)
        self.pose = Frame(track_id=0, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.25, 0.25, 0.5, 0.5))})

    def upload_two(self) -> ImageSnapshot:
        """The first image's snapshot, a newer image uploaded after it."""
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 1.0, straightened=True))
        given: ImageSnapshot = self.snapshots[-1]
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 2.0, straightened=True))
        return given

    def test_the_crop_is_cut_from_the_images_it_was_given(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        cut: list = []
        crops.add_set_callback(lambda frames, images, _: cut.append((frames, images)))
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(cut[0][0][0].timestamp, 1.0)            # stamped with the given image's capture time
        self.assertIn(0, cut[0][1])

    def test_the_crop_carries_its_player_s_birth(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        cut: list = []
        crops.add_set_callback(lambda frames, images, _: cut.append(images))
        crops.process({0: self.pose}, self.upload_two(), births={0: 0.5})
        crops.process({0: self.pose}, ({0: None}, {0: 2.5}, None), births={0: 0.5})     # an upload dropped before
        self.assertEqual([images[0].created_at for images in cut], [0.5, 0.5])

    def test_every_size_is_cut_from_the_same_images_and_region(self) -> None:
        pose_crop, segmentation_crop = crop_of(192, 256), crop_of(768, 1024)
        crops = CropStep(pose_crop, segmentation_crop, max_players=4)
        cut: dict[str, tuple] = {}
        def cut_as(size: str):
            def on_cut(frames, images, timestamps) -> None:
                cut.setdefault(size, (frames, images))
            return on_cut
        crops.add_set_callback(cut_as('pose'))
        crops.add_set_callback(cut_as('segmentation'), segmentation_crop.settings)
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(tuple(cut['pose'][1][0].crop.shape), (3, 256, 192))
        self.assertEqual(tuple(cut['segmentation'][1][0].crop.shape), (3, 1024, 768))
        self.assertEqual(cut['segmentation'][0][0].timestamp, 1.0)                                  # the same images
        self.assertEqual(cut['segmentation'][0][0][BBox].to_rect(), cut['pose'][0][0][BBox].to_rect())   # one region
        self.assertIs(cut['segmentation'][1][0].ready, cut['pose'][1][0].ready)                      # one pass

    def test_the_set_is_handed_on_with_each_camera_s_time(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        told: list[tuple[set, dict[int, float]]] = []
        crops.add_set_callback(lambda frames, images, timestamps: told.append((set(frames or {}), timestamps)))
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(told, [({0}, {0: 1.0})])

    def test_a_set_not_the_model_s_turn_is_not_cut_and_handed_on_as_none(self) -> None:
        pose_crop, segmentation_crop = crop_of(192, 256, EveryOther()), crop_of(768, 1024)
        crops = CropStep(pose_crop, segmentation_crop, max_players=4)
        cut: dict[str, int] = {'pose': 0, 'segmentation': 0}
        def count(size: str):
            def on_cut(frames, images, timestamps) -> None:
                if frames is not None:
                    cut[size] += 1
            return on_cut
        crops.add_set_callback(count('pose'))
        crops.add_set_callback(count('segmentation'), segmentation_crop.settings)
        told: list[tuple[set | None, dict[int, float]]] = []
        crops.add_set_callback(lambda frames, images, timestamps: told.append((None if frames is None else set(frames), timestamps)))
        snapshot: ImageSnapshot = self.upload_two()
        for index in range(4):
            crops.process({0: self.pose}, snapshot, index=index)
        self.assertEqual(cut, {'pose': 2, 'segmentation': 4})
        self.assertEqual(told, [({0}, {0: 1.0}), (None, {0: 1.0})] * 2)

    def test_a_cut_with_nobody_is_told_apart_from_an_image_not_cut(self) -> None:
        pose_crop = crop_of(model=EveryOther())
        crops = CropStep(pose_crop, max_players=4)
        cut: list = []
        crops.add_set_callback(lambda frames, images, _: frames is not None and cut.append(frames))
        told: list[tuple[set | None, dict[int, float]]] = []
        crops.add_set_callback(lambda frames, images, timestamps: told.append((None if frames is None else set(frames), timestamps)))
        snapshot: ImageSnapshot = self.upload_two()
        for index in range(2):
            crops.process({}, snapshot, index=index)
        self.assertEqual(cut, [{}])
        self.assertEqual(told, [(set(), {0: 1.0}), (None, {0: 1.0})])     # nobody, then not cut: each names its image

    def test_a_crop_it_does_not_cut_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            CropStep(crop_of(), max_players=4).add_set_callback(lambda frames, images, _: None, crop_of().settings)

    def test_an_image_that_is_none_hands_on_its_poses_with_their_crops_none(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        cut: list = []
        crops.add_set_callback(lambda frames, images, _: cut.append((frames, images)))
        told: list[tuple[set | None, dict[int, float]]] = []
        crops.add_set_callback(lambda frames, images, timestamps: told.append((None if frames is None else set(frames), timestamps)))
        crops.process({0: self.pose}, ({0: None}, {0: 0.5}, None))      # an upload dropped before
        self.assertEqual(len(cut), 1)
        frames, images = cut[0]
        self.assertEqual((set(frames), frames[0].timestamp, images[0].crop), ({0}, 0.5, None))   # stamped with its image's time
        self.assertEqual(told, [({0}, {0: 0.5})])       # cut: its results come, NaN and None

    def test_a_pose_whose_box_is_nan_goes_on_with_its_crop_none(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        cut: list = []
        crops.add_set_callback(lambda frames, images, _: cut.append((frames, images)))
        stale = Frame(track_id=1, cam_id=0, timestamp=1.0)             # its last detection past the timeout
        crops.process({0: self.pose, 1: stale}, self.upload_two())
        frames, images = cut[0]
        self.assertEqual((set(frames), images[0].crop is None, images[1].crop), ({0, 1}, False, None))

    def test_a_lost_player_s_pose_crop_is_cut_around_its_last_pose_and_the_others_at_the_box(self) -> None:
        pose_crop, segmentation_crop = crop_of(100, 100), crop_of(100, 100)
        pose_crop.settings.padding = 0.5
        crops = CropStep(pose_crop, segmentation_crop, max_players=4)
        boxes: dict[str, Rect] = {}
        crops.add_set_callback(lambda frames, _, __: boxes.update(pose=frames[0][BBox].to_rect()))
        crops.add_set_callback(lambda frames, _, __: boxes.update(segmentation=frames[0][BBox].to_rect()), segmentation_crop.settings)
        n: int = len(PointLandmark)
        x, y, scores = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, np.float32)
        x[:2], y[:2], scores[:2] = (0.5, 1.0), (0.25, 0.75), (0.9, 0.01)        # 0.5 to 0.75 of the image, 0.375 to 0.625
        with_points = Frame(0, 0, 1.0, {BBox: self.pose[BBox], Points2D: Points2D.from_xy_arrays(x, y, scores)})
        snapshot: ImageSnapshot = self.upload_two()

        def cut(lost: dict[int, float], crop: str = 'pose') -> tuple[float, float, float]:
            crops.process({0: self.pose}, snapshot, lost)
            return round(boxes[crop].center.x, 3), round(boxes[crop].center.y, 3), round(boxes[crop].width, 3)
        at_the_box: tuple[float, float, float] = cut({0: 0.5})      # without a last pose
        self.assertEqual(at_the_box[:2], (0.5, 0.5))
        crops.set_last_poses({0: with_points}, {0: 1.0})
        crops.set_last_poses({0: Frame(0, 0, 1.1, {BBox: self.pose[BBox]})}, {0: 1.1})     # one without points changes nothing
        self.assertEqual(cut({0: 0.5}), (0.625, 0.5, 0.375))
        self.assertEqual(cut({0: 0.5}, 'segmentation')[:2], (0.5, 0.5))
        self.assertEqual(cut({}), at_the_box)                       # found
        self.assertEqual(cut({0: 1.5}), at_the_box)                 # the last pose is the slot's player before

    def test_a_player_past_max_players_is_counted_and_goes_on_with_its_crop_none(self) -> None:
        settings = PoseDetectorSettings(padding=0.0)
        settings.initialize()
        crops = CropStep(Crop(settings, 192, 256), max_players=1)
        cut: list = []
        crops.add_set_callback(lambda frames, images, _: cut.append((frames, images)))
        other = Frame(track_id=1, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.1, 0.1, 0.2, 0.2))})
        crops.process({0: self.pose, 1: other}, self.upload_two())
        frames, images = cut[0]
        self.assertEqual((set(frames), frames[1].timestamp, images[0].crop is None, images[1].crop), ({0, 1}, 1.0, False, None))
        self.assertEqual(crops._cut_warnings[crops._key(None)].total, 1)

    def test_a_player_past_the_largest_batch_is_counted_and_goes_on_with_its_crop_none(self) -> None:
        pose_crop, segmentation_crop = crop_of(model=Batch(2)), crop_of(768, 1024, Batch(1))
        crops = CropStep(pose_crop, segmentation_crop, max_players=4)
        cut: dict[str, tuple] = {}
        crops.add_set_callback(lambda frames, images, _: cut.update(pose=(frames, images)))
        crops.add_set_callback(lambda frames, images, _: cut.update(segmentation=(frames, images)), segmentation_crop.settings)
        others = {i: Frame(track_id=i, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.1, 0.1, 0.2, 0.2))}) for i in (1, 2)}
        crops.process({0: self.pose, **others}, self.upload_two())
        for size, ran in (('pose', [True, True, False]), ('segmentation', [True, False, False])):
            frames, images = cut[size]
            self.assertEqual(sorted(frames), [0, 1, 2])                              # every player goes on
            self.assertEqual([images[i].crop is not None for i in range(3)], ran)
            self.assertEqual(frames[2].timestamp, 1.0)                              # at its image's capture time
        self.assertEqual([crops._cut_warnings[c].total for c in (pose_crop, segmentation_crop)], [1, 2])

    def test_the_finished_crops_are_written_when_handed_on(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        finished: list[bool] = []

        def on_finished(frames, images, timestamps) -> None:
            ready = images[0].ready
            assert ready is not None
            finished.append(ready.query())
        crops.add_finished_set_callback(on_finished)
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(finished, [True])

    def test_a_finished_set_off_the_model_s_turn_is_handed_on_as_none_without_a_wait(self) -> None:
        crops = CropStep(crop_of(model=EveryOther()), max_players=4)
        finished: list = []
        crops.add_finished_set_callback(lambda frames, images, timestamps: finished.append((frames, images, timestamps)))
        crops._stream = FailingStream()                 # a wait would fail and log
        crops.process({0: self.pose}, self.upload_two(), index=1)
        self.assertEqual(finished, [(None, {}, {0: 1.0})])

    def test_a_failed_wait_for_the_stream_hands_the_finished_crops_on_none_and_the_crops_once(self) -> None:
        crops = CropStep(crop_of(), max_players=4)
        cut: list = []
        finished: list = []
        crops.add_set_callback(lambda frames, images, _: cut.append(images))
        crops.add_finished_set_callback(lambda frames, images, timestamps: finished.append((set(frames), images[0].crop)))
        crops._stream = FailingStream()
        with self.assertLogs('modules.perception.crop_step', 'ERROR'):
            crops.process({0: self.pose}, self.upload_two())
        self.assertEqual((len(cut), cut[0][0].crop is None, finished), (1, False, [({0}, None)]))



@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class CropStampTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = SerialUploader()
        self.snapshots: list[ImageSnapshot] = []
        self.uploader.add_snapshot_callback(self.snapshots.append)
        self.settings = PoseDetectorSettings(padding=0.0)
        self.settings.initialize()
        self.crops = CropStep(Crop(self.settings, 384, 512), max_players=4)
        self.results: list[FrameDict] = []
        self.crops.add_set_callback(lambda poses, crops, _: self.results.append(poses))

    def test_the_uploader_hands_on_each_image_with_its_capture_time(self) -> None:
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 12.5, straightened=True))
        images, timestamps, _ = self.snapshots[-1]
        self.assertEqual(set(images), {0})
        self.assertEqual(timestamps, {0: 12.5})

    def test_a_pose_takes_the_time_of_the_image_it_is_cropped_from(self) -> None:
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 12.5, straightened=True))
        images, timestamps, ready = self.snapshots[-1]
        pose = Frame(track_id=0, cam_id=0, timestamp=12.4833, features={BBox: BBox.from_rect(Rect(0.25, 0.25, 0.5, 0.5))})
        self.crops.process({0: pose}, (images, timestamps, ready))
        self.assertEqual(self.results[0][0].timestamp, 12.5)

    def test_without_crops_it_hands_on_nothing_and_takes_no_callback(self) -> None:
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 12.5, straightened=True))
        pose = Frame(track_id=0, cam_id=0, timestamp=12.5, features={BBox: BBox.from_rect(Rect(0.25, 0.25, 0.5, 0.5))})
        crops = CropStep(max_players=4)
        crops.process({0: pose}, self.snapshots[-1], {0: 12.0})
        with self.assertRaisesRegex(ValueError, 'no crops'):
            crops.add_set_callback(lambda poses, crops, _: self.results.append(poses))
        self.assertEqual(self.results, [])

    def test_the_crops_are_queued_with_the_event_their_readers_wait_on(self) -> None:
        crops: list = []
        self.crops.add_set_callback(lambda poses, images, _: crops.append(images))
        image = np.zeros((48, 64, 3), np.uint8)
        image[:, 16:48] = 255                                    # white in the middle half of each row
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, image, 1.0, straightened=True))
        images, timestamps, ready = self.snapshots[-1]
        pose = Frame(track_id=0, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.25, 0.0, 0.5, 1.0))})
        self.crops.process({0: pose}, (images, timestamps, ready))
        cut = crops[0][0]
        self.assertIsNotNone(cut.ready)
        reader = torch.cuda.Stream()
        reader.wait_event(cut.ready)
        with torch.cuda.stream(reader):
            middle = float(cut.crop[:, cut.crop.shape[1] // 2, cut.crop.shape[2] // 2].float().mean())
        self.assertAlmostEqual(middle, 1.0, places=2)


if __name__ == '__main__':
    unittest.main()
