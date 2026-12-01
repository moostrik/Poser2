"""The crop step with the pose model behind it: the crops cut from exactly the images it is handed, never a newer
upload, at every size from the same images and boxes, each size at its interval, the poses asked told per camera, an
image that is None or a box that is NaN cut from nothing, the finished crops written; with the host model off every
player comes out without points.
Runs on a CUDA install; the pose model is built, not loaded."""

import unittest

import numpy as np
import torch

from modules.camera import CameraFrame, FrameType
from modules.perception import CropExtractor, CropExtractorSettings, ImageSnapshot, SerialUploader, SerialUploaderSettings, crop, pose
from modules.perception.tests.wait import FailingStream
from modules.pose import BBox, Frame, PointLandmark, Points2D
from modules.utils import Rect


def crop_of(width: int = 192, height: int = 256) -> tuple[CropExtractorSettings, int, int]:
    """One crop: its settings and its size."""
    settings = CropExtractorSettings()
    settings.initialize()
    return settings, width, height


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class CropStepTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = SerialUploader(SerialUploaderSettings())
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
        crops = CropExtractor(crop_of())
        cut: list = []
        crops.add_image_callback(lambda frames, images: cut.append((frames, images)))
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(cut[0][0][0].timestamp, 1.0)            # stamped with the given image's capture time
        self.assertIn(0, cut[0][1])

    def test_every_size_is_cut_from_the_same_images_and_region(self) -> None:
        pose_crop, segmentation_crop = crop_of(192, 256), crop_of(768, 1024)
        crops = CropExtractor(pose_crop, segmentation_crop)
        cut: dict[str, tuple] = {}
        def cut_as(size: str):
            def on_cut(frames, images) -> None:
                cut.setdefault(size, (frames, images))
            return on_cut
        crops.add_image_callback(cut_as('pose'))
        crops.add_image_callback(cut_as('segmentation'), segmentation_crop[0])
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(tuple(cut['pose'][1][0].crop.shape), (3, 256, 192))
        self.assertEqual(tuple(cut['segmentation'][1][0].crop.shape), (3, 1024, 768))
        self.assertEqual(cut['segmentation'][0][0].timestamp, 1.0)                                  # the same images
        self.assertEqual(cut['segmentation'][0][0][BBox].to_rect(), cut['pose'][0][0][BBox].to_rect())   # one region
        self.assertIs(cut['segmentation'][1][0].ready, cut['pose'][1][0].ready)                      # one pass

    def test_the_poses_asked_are_told_per_camera_with_its_time(self) -> None:
        crops = CropExtractor(crop_of())
        asked: list[tuple[int, float, set]] = []
        crops.add_asked_callback(lambda timestamp, cam_id, poses: asked.append((cam_id, timestamp, set(poses))))
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(asked, [(0, 1.0, {0})])

    def test_with_interval_two_every_other_submit_is_cut_and_the_others_told_not_asked(self) -> None:
        pose_crop, segmentation_crop = crop_of(192, 256), crop_of(768, 1024)
        pose_crop[0].interval = 2
        crops = CropExtractor(pose_crop, segmentation_crop)
        cut: dict[str, int] = {'pose': 0, 'segmentation': 0}
        def count(size: str):
            def on_cut(frames, images) -> None:
                cut[size] += 1
            return on_cut
        crops.add_image_callback(count('pose'))
        crops.add_image_callback(count('segmentation'), segmentation_crop[0])
        asked: list[set | None] = []
        crops.add_asked_callback(lambda timestamp, cam_id, poses: asked.append(None if poses is None else set(poses)))
        snapshot: ImageSnapshot = self.upload_two()
        for index in range(4):
            crops.process({0: self.pose}, snapshot, index=index)
        self.assertEqual(cut, {'pose': 2, 'segmentation': 4})
        self.assertEqual(asked, [{0}, None, {0}, None])

    def test_a_choice_says_which_camera_s_images_the_first_size_cuts_in_place_of_its_interval(self) -> None:
        class Choice:
            def cuts(self, cam_id: int, timestamp: float) -> bool:
                return (cam_id, timestamp) in ((0, 1.0), (1, 1.5))

        pose_crop, segmentation_crop = crop_of(192, 256), crop_of(768, 1024)
        pose_crop[0].interval = 2
        crops = CropExtractor(pose_crop, segmentation_crop, choice=Choice())
        cut: list[tuple[str, set]] = []
        crops.add_image_callback(lambda frames, images: cut.append(('pose', set(frames))))
        crops.add_image_callback(lambda frames, images: cut.append(('segmentation', set(frames))), segmentation_crop[0])
        captured: list[dict[int, float]] = []
        crops.add_set_callback(lambda frames, images, timestamps: captured.append(timestamps))
        asked: list[tuple[int, set | None]] = []
        crops.add_asked_callback(lambda timestamp, cam_id, poses: asked.append((cam_id, None if poses is None else set(poses))))
        images, _, ready = self.upload_two()
        both = {0: images[0], 1: images[0]}
        players = {0: self.pose, 1: Frame(track_id=1, cam_id=1, timestamp=1.0, features={BBox: self.pose[BBox]})}
        crops.process(players, (both, {0: 1.0, 1: 1.0}, ready))     # camera 0 alone
        crops.process(players, (both, {0: 1.5, 1: 1.5}, ready))     # camera 1 alone, which the interval would pass
        crops.process(players, (both, {0: 2.0, 1: 2.0}, ready))     # neither
        self.assertEqual(cut, [('pose', {0}), ('segmentation', {0, 1}), ('pose', {1}), ('segmentation', {0, 1}), ('segmentation', {0, 1})])
        self.assertEqual(captured, [{0: 1.0}, {1: 1.5}])            # the cameras cut, with their captures
        self.assertEqual(asked, [(0, {0}), (1, None), (0, None), (1, {1}), (0, None), (1, None)])

    def test_a_cut_with_nobody_is_told_apart_from_an_image_not_cut(self) -> None:
        pose_crop = crop_of()
        pose_crop[0].interval = 2
        crops = CropExtractor(pose_crop)
        cut: list = []
        crops.add_image_callback(lambda frames, images: cut.append(frames))
        captured: list[dict[int, float]] = []
        crops.add_set_callback(lambda frames, images, timestamps: captured.append(timestamps))
        asked: list[set | None] = []
        crops.add_asked_callback(lambda timestamp, cam_id, poses: asked.append(None if poses is None else set(poses)))
        snapshot: ImageSnapshot = self.upload_two()
        for index in range(2):
            crops.process({}, snapshot, index=index)
        self.assertEqual((cut, asked), ([{}], [set(), None]))
        self.assertEqual(captured, [{0: 1.0}])                  # the set with nobody in it names its image

    def test_a_crop_it_does_not_cut_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            CropExtractor(crop_of()).add_image_callback(lambda frames, images: None, crop_of()[0])

    def test_an_image_that_is_none_hands_on_its_poses_with_their_crops_none(self) -> None:
        crops = CropExtractor(crop_of())
        cut: list = []
        crops.add_image_callback(lambda frames, images: cut.append((frames, images)))
        asked: list[tuple[int, float, set]] = []
        crops.add_asked_callback(lambda timestamp, cam_id, poses: asked.append((cam_id, timestamp, set(poses))))
        crops.process({0: self.pose}, ({0: None}, {0: 0.5}, None))      # an upload dropped before
        self.assertEqual(len(cut), 1)
        frames, images = cut[0]
        self.assertEqual((set(frames), frames[0].timestamp, images[0].crop), ({0}, 0.5, None))   # stamped with its image's time
        self.assertEqual(asked, [(0, 0.5, {0})])        # its results come, NaN and None

    def test_a_pose_whose_box_is_nan_goes_on_with_its_crop_none(self) -> None:
        crops = CropExtractor(crop_of())
        cut: list = []
        crops.add_image_callback(lambda frames, images: cut.append((frames, images)))
        stale = Frame(track_id=1, cam_id=0, timestamp=1.0)             # its last detection past the timeout
        crops.process({0: self.pose, 1: stale}, self.upload_two())
        frames, images = cut[0]
        self.assertEqual((set(frames), images[0].crop is None, images[1].crop), ({0, 1}, False, None))

    def test_a_lost_player_s_pose_crop_is_cut_around_its_last_pose_and_the_others_at_the_box(self) -> None:
        pose_crop, segmentation_crop = crop_of(100, 100), crop_of(100, 100)
        pose_crop[0].padding = 0.5
        crops = CropExtractor(pose_crop, segmentation_crop)
        boxes: dict[str, Rect] = {}
        crops.add_image_callback(lambda frames, _: boxes.update(pose=frames[0][BBox].to_rect()))
        crops.add_image_callback(lambda frames, _: boxes.update(segmentation=frames[0][BBox].to_rect()), segmentation_crop[0])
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
        settings = CropExtractorSettings(max_players=1)
        settings.initialize()
        crops = CropExtractor((settings, 192, 256))
        cut: list = []
        crops.add_image_callback(lambda frames, images: cut.append((frames, images)))
        other = Frame(track_id=1, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.1, 0.1, 0.2, 0.2))})
        crops.process({0: self.pose, 1: other}, self.upload_two())
        frames, images = cut[0]
        self.assertEqual((set(frames), frames[1].timestamp, images[0].crop is None, images[1].crop), ({0, 1}, 1.0, False, None))
        self.assertEqual(crops._cut_warning.total, 1)

    def test_the_finished_crops_are_written_when_handed_on(self) -> None:
        crops = CropExtractor(crop_of())
        finished: list[bool] = []

        def on_finished(frames, images) -> None:
            ready = images[0].ready
            assert ready is not None
            finished.append(ready.query())
        crops.add_finished_image_callback(on_finished)
        crops.process({0: self.pose}, self.upload_two())
        self.assertEqual(finished, [True])

    def test_a_failed_wait_for_the_stream_hands_the_finished_crops_on_none_and_the_crops_once(self) -> None:
        crops = CropExtractor(crop_of())
        cut: list = []
        finished: list = []
        crops.add_image_callback(lambda frames, images: cut.append(images))
        crops.add_finished_image_callback(lambda frames, images: finished.append((set(frames), images[0].crop)))
        crops._stream = FailingStream()
        with self.assertLogs('modules.perception.preprocessing.crop_extractor', 'ERROR'):
            crops.process({0: self.pose}, self.upload_two())
        self.assertEqual((len(cut), cut[0][0].crop is None, finished), (1, False, [({0}, None)]))

    def test_with_the_host_model_off_every_player_goes_on_without_points(self) -> None:
        pose_settings = pose.PoseEstimatorSettings()
        pose_settings.initialize()
        pose_settings.enabled = False
        estimator = pose.PoseEstimator(pose_settings)
        crops = CropExtractor(crop_of())
        crops.add_set_callback(estimator.submit)
        out: list = []
        estimator.add_pose_set_callback(lambda frames, _timestamps: out.append(frames))
        self.uploader._upload(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 1.0, straightened=True))
        n: int = len(PointLandmark)
        keypoints = Points2D.from_xy_arrays(np.full(n, 0.5), np.full(n, 0.5), np.full(n, 0.9, np.float32))
        with_points = Frame(track_id=0, cam_id=0, timestamp=1.0,
                            features={BBox: BBox.from_rect(Rect(0.25, 0.25, 0.5, 0.5)), Points2D: keypoints})
        without = Frame(track_id=1, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.1, 0.1, 0.2, 0.2))})
        crops.process({0: with_points, 1: without}, self.snapshots[-1])
        self.assertEqual(len(out), 1)
        self.assertEqual(set(out[0]), {0, 1})                   # every player goes on
        for track_id in (0, 1):                                 # whatever it carries
            self.assertTrue(np.all(np.isnan(out[0][track_id][Points2D].values)))


if __name__ == '__main__':
    unittest.main()
