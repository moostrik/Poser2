"""Tests for Perception: which of the tracker's players become frames, what they carry, the box predicted to the
image's capture time, and the thread that hands each image set to the crop step in order, a dropped one with its
images None; the turns of the crop step and the detector, from one count."""

import math
import threading
import time
import unittest
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from modules.pose import Azimuth, BBox, BBoxAzimuth, Distance, Frame, FrameDict, Points2D
from modules.camera import TrackingStatus, Tracklet
from modules.perception import BoxPredictor, BoxPredictorSettings, Perception
from modules.perception.pose.pose_set import PoseSetCallbackMixin
from modules.tracker import PanoramicAnnotation
from modules.utils import Rect

SIZES: dict[int, tuple[int, int]] = {0: (640, 480), 1: (640, 480)}


def stamps(t: float) -> dict[str, float]:
    """A tracklet's three times, all `t`."""
    return {'timestamp': t, 'created_at': t, 'last_active': t}


def tracklet(track_id: int, t: float = 0.0, world_angle: float | None = None, zone_distance: float = math.nan,
             cam_id: int = 0, roi: Rect = Rect(x=0.4, y=0.2, width=0.1, height=0.6),
             created_at: float | None = None) -> Tracklet[PanoramicAnnotation | None]:
    annotation = None if world_angle is None else PanoramicAnnotation(10.0, world_angle, False, zone_distance=zone_distance)
    times: dict[str, float] = stamps(t)
    if created_at is not None:
        times['created_at'] = created_at
    return Tracklet(cam_id=cam_id, track_id=track_id, roi=roi, annotation=annotation, **times)


class FakeCrops:
    """The crop step: notes each set it is handed, its image there or None (dropped), and on which thread."""

    def __init__(self) -> None:
        self.heard: list[tuple[str, float, str, FrameDict]] = []
        self.lost: dict[int, float] = {}
        self.indices: list[int] = []
        self.hold: threading.Event | None = None
        self.held: threading.Event = threading.Event()

    def process(self, frames: FrameDict, snapshot: tuple, lost: Mapping[int, float], index: int,
                births: Mapping[int, float] | None = None) -> None:
        self.indices.append(index)
        self.lost = dict(lost)
        if self.hold is not None and not self.held.is_set():
            self.held.set()
            self.hold.wait(2.0)
        kind: str = 'cut' if snapshot[0][0] is not None else 'none'
        self.heard.append((kind, snapshot[1][0], threading.current_thread().name, frames))


class FakeDetector:
    """The host detector: notes each image it is handed, after which crop step call."""

    def __init__(self, crops: FakeCrops) -> None:
        self.crops: FakeCrops = crops
        self.heard: list[tuple[str, int, float, int]] = []

    def is_due(self, index: int) -> bool:
        return True

    def submit(self, image) -> None:
        self.heard.append(('run', image.cam_id, image.timestamp, len(self.crops.heard)))


class FakePoses(PoseSetCallbackMixin):
    """A producer of poses."""


class _Image:
    """An image tensor's shape, all the stage reads of it: (3, height, width)."""
    shape = (3, 480, 640)


def image_set(t: float) -> tuple:
    """Camera 0's image captured at `t`, as the uploader hands it on."""
    return ({0: _Image()}, {0: t}, object())


def dropped_upload(t: float) -> tuple:
    """Camera 0's upload captured at `t` that the uploader dropped: its image None."""
    return ({0: None}, {0: t}, None)


class PerceptionCase(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = BoxPredictorSettings()
        self.settings.max_age = 1.0
        self.crops = FakeCrops()
        self.perception = Perception(4, self.crops, FakePoses(), box_predictor=BoxPredictor(self.settings))

    def frames(self, timestamps: dict[int, float], perception: Perception | None = None) -> FrameDict:
        perception = perception or self.perception
        return perception.frames(timestamps, SIZES, perception._tracklets)


def boxed(frames: FrameDict) -> set[int]:
    """The players whose box is known: the ones the crop step cuts."""
    return {track_id for track_id, frame in frames.items() if frame[BBox].valid_count == len(BBox.enum())}


class TestMaxAge(PerceptionCase):
    """A player last detected longer ago than the box predictor's `max_age` goes on with its box NaN, so it is not cropped,
    until the tracker ends it."""

    def test_a_fresh_box_is_posed(self) -> None:
        self.perception.set_tracklets({0: tracklet(0, 10.0)})
        self.assertEqual(boxed(self.frames({0: 10.0})), {0})

    def test_a_stale_box_goes_on_nan_until_the_tracker_ends_the_player(self) -> None:
        self.perception.set_tracklets({0: tracklet(0, 8.5), 1: tracklet(1, 10.0)})
        frames = self.frames({0: 10.0})
        self.assertEqual((set(frames), boxed(frames)), ({0, 1}, {1}))
        self.assertTrue(np.all(np.isnan(frames[0][Points2D].values)))
        self.perception.set_tracklets({1: tracklet(1, 10.0)})                # the tracker ended player 0
        self.assertEqual(set(self.frames({0: 10.1})), {1})

    def test_a_latched_box_goes_stale_between_tracker_updates(self) -> None:
        self.perception.set_tracklets({0: tracklet(0, 9.5)})
        self.assertEqual(boxed(self.frames({0: 10.0})), {0})
        self.assertEqual(boxed(self.frames({0: 10.6})), set())

    def test_a_player_is_judged_on_its_own_cameras_time(self) -> None:
        self.perception.set_tracklets({0: tracklet(0, 9.5, cam_id=0), 1: tracklet(1, 9.5, cam_id=1)})
        # camera 1's image of the set was captured 0.6 s later than camera 0's: its player is 1.1 s old there
        self.assertEqual(boxed(self.frames({0: 10.0, 1: 10.6})), {0})

    def test_a_player_whose_camera_is_not_in_the_set_is_not_posed(self) -> None:
        self.perception.set_tracklets({0: tracklet(0, 10.0, cam_id=0), 1: tracklet(1, 10.0, cam_id=1)})
        self.assertEqual(set(self.frames({0: 10.0})), {0})


class TestWithoutBoxPredictor(PerceptionCase):
    """Without a box predictor the tracker's `stay.timeout` is the one timeout."""

    def test_a_stale_box_is_still_cropped_until_the_tracker_ends_the_player(self) -> None:
        perception = Perception(4, self.crops, FakePoses())
        perception.set_tracklets({0: tracklet(0, 1.0), 1: tracklet(1, 10.0)})
        self.assertEqual(boxed(self.frames({0: 10.0}, perception)), {0, 1})
        perception.set_tracklets({1: tracklet(1, 10.0)})                     # the tracker ended player 0
        self.assertEqual(set(self.frames({0: 10.1}, perception)), {1})


class TestFrameContents(PerceptionCase):

    def test_the_box_the_world_azimuth_and_the_images_time_are_carried(self) -> None:
        self.perception.set_tracklets({2: tracklet(2, 9.9, world_angle=90.0)})
        frame = self.frames({0: 10.0})[2]
        self.assertAlmostEqual(frame[BBox].to_rect().bottom, 0.8, places=5)
        self.assertAlmostEqual(frame[BBoxAzimuth].value, math.pi / 2.0, places=5)
        self.assertNotIn(Azimuth, frame)          # the eye azimuth is derived downstream
        self.assertEqual(frame.timestamp, 10.0)

    def test_the_distance_in_the_zone_is_carried(self) -> None:
        self.perception.set_tracklets({2: tracklet(2, 10.0, world_angle=90.0, zone_distance=0.25)})
        distance = self.frames({0: 10.0})[2][Distance]
        self.assertAlmostEqual(distance.value, 0.25, places=6)
        self.assertEqual(distance.score, 1.0)

    def test_without_a_reading_the_distance_is_absent(self) -> None:
        self.perception.set_tracklets({1: tracklet(1, 10.0, world_angle=90.0), 2: tracklet(2, 10.0)})
        frames = self.frames({0: 10.0})
        for id in (1, 2):                         # no reading; no panoramic annotation
            with self.subTest(id=id):
                self.assertNotIn(Distance, frames[id])
                self.assertTrue(math.isnan(frames[id][Distance].value))
                self.assertEqual(frames[id][Distance].score, 0.0)

    def test_an_id_beyond_the_slots_warns_and_is_not_posed(self) -> None:
        with self.assertLogs('modules.perception.perception', level='WARNING'):
            self.perception.set_tracklets({5: tracklet(5, 10.0)})
        self.assertEqual(self.frames({0: 10.0}), {})


class TestBoxPrediction(PerceptionCase):
    """With the box predictor `enabled`, a player's box is predicted to the image's capture time from its tracklets' times."""

    def walk(self, until: float) -> None:
        """A player walking right at 0.3 of the image a second, its box measured at 30 fps up to `until`."""
        for frame in range(int(until * 30) + 1):
            t: float = frame / 30.0
            self.perception.set_tracklets({0: tracklet(0, t, roi=Rect(0.1 + 0.3 * t, 0.2, 0.1, 0.6), created_at=0.0)})
            self.frames({0: t})

    def test_a_box_is_predicted_to_the_images_capture_time(self) -> None:
        self.settings.enabled = True
        self.walk(2.0)
        box = self.frames({0: 2.1})[0][BBox].to_rect()       # the image 0.1 s after the last tracklet
        self.assertAlmostEqual(box.x, 0.1 + 0.3 * 2.1, delta=0.005)
        self.assertAlmostEqual(box.width, 0.1, delta=0.005)

    def test_nis_is_written_once_a_second_from_the_boxes_the_filter_took(self) -> None:
        self.settings.enabled = True
        self.walk(0.9)
        self.assertEqual(self.settings.nis, 0.0)             # not before a second has passed
        self.walk(2.0)
        self.assertGreater(self.settings.nis, 0.0)
        self.assertLess(self.settings.nis, 0.5)              # a box at constant speed, measured without jitter

    def test_jitter_and_level_are_read_at_each_box(self) -> None:
        self.settings.enabled = True
        self.walk(1.0)
        self.settings.jitter = 0.1                           # the boxes are doubted: the filter barely follows a jump
        self.perception.set_tracklets({0: tracklet(0, 1.04, roi=Rect(0.5, 0.2, 0.1, 0.6), created_at=0.0)})
        box = self.frames({0: 1.04})[0][BBox].to_rect()
        self.assertLess(box.x, 0.45)

    def test_without_it_the_trackers_box_stands(self) -> None:
        self.walk(2.0)
        box = self.frames({0: 2.1})[0][BBox].to_rect()
        self.assertAlmostEqual(box.x, 0.1 + 0.3 * 2.0, places=5)

    def test_without_a_box_predictor_the_trackers_box_stands(self) -> None:
        self.perception = Perception(4, self.crops, FakePoses())
        self.walk(2.0)
        self.assertAlmostEqual(self.frames({0: 2.1})[0][BBox].to_rect().x, 0.1 + 0.3 * 2.0, places=5)

    def test_a_new_player_on_the_slot_starts_a_new_filter(self) -> None:
        self.settings.enabled = True
        self.walk(2.0)
        self.perception.set_tracklets({0: tracklet(0, 2.1, roi=Rect(0.8, 0.2, 0.1, 0.6))})     # born at 2.1
        box = self.frames({0: 2.2})[0][BBox].to_rect()
        self.assertAlmostEqual(box.x, 0.8, places=5)


class TestThread(PerceptionCase):
    """`submit` queues an image set for the thread, which hands it to the crop step; a dropped one goes on in its place
    with its images None."""

    def setUp(self) -> None:
        super().setUp()
        self.perception.set_tracklets({0: tracklet(0, 10.0)})

    def tearDown(self) -> None:
        self.perception.stop()

    def wait_for(self, count: int) -> None:
        end: float = time.perf_counter() + 1.0
        while len(self.crops.heard) < count and time.perf_counter() < end:
            time.sleep(0.001)

    def test_a_set_runs_on_the_thread_with_its_frames(self) -> None:
        self.perception.start()
        self.perception.submit(image_set(10.0))
        self.wait_for(1)
        kind, t, thread, frames = self.crops.heard[0]
        self.assertEqual((kind, t, thread, set(frames)), ('cut', 10.0, 'Perception', {0}))

    def test_the_crop_step_hears_which_players_the_tracker_lost_and_their_birth(self) -> None:
        lost = replace(tracklet(1, 10.0, created_at=7.0), status=TrackingStatus.LOST)
        self.perception.set_tracklets({0: tracklet(0, 10.0), 1: lost})
        self.perception.start()
        self.perception.submit(image_set(10.0))
        self.wait_for(1)
        self.assertEqual((set(self.crops.heard[0][3]), self.crops.lost), ({0, 1}, {1: 7.0}))

    def test_beyond_two_waiting_the_oldest_goes_on_with_its_images_none_and_is_counted(self) -> None:
        self.crops.hold = threading.Event()
        self.perception.start()
        self.perception.submit(image_set(10.0))
        self.assertTrue(self.crops.held.wait(1.0))          # the thread is held: what comes now waits
        for t in (10.1, 10.2, 10.3):
            self.perception.submit(image_set(t))
        self.crops.hold.set()
        self.wait_for(4)
        self.assertEqual([(kind, round(t, 3)) for kind, t, _, _ in self.crops.heard],
                         [('cut', 10.0), ('none', 10.1), ('cut', 10.2), ('cut', 10.3)])
        self.assertEqual(set(self.crops.heard[1][3]), {0})  # the dropped set's frames, for the models' NaN results
        self.assertEqual(self.perception._stage.dropped, 1)

    def test_a_dropped_upload_goes_through_as_a_set_whose_image_is_none(self) -> None:
        self.perception.start()
        for count, item in enumerate((image_set(10.0), dropped_upload(10.1), image_set(10.2)), 1):
            self.perception.submit(item)
            self.wait_for(count)                        # one at a time: none is dropped here
        self.assertEqual([(kind, round(t, 3), set(frames)) for kind, t, _, frames in self.crops.heard],
                         [('cut', 10.0, {0}), ('none', 10.1, {0}), ('cut', 10.2, {0})])
        self.assertEqual(self.perception._stage.dropped, 0)

    def test_a_failed_crop_step_hands_its_set_on_once_with_its_images_none_and_counts_it_once(self) -> None:
        process = self.crops.process

        def failing(frames: FrameDict, snapshot: tuple, lost: Mapping[int, float], index: int,
                    births: Mapping[int, float] | None = None) -> None:
            if snapshot[1][0] == 10.1 and snapshot[0][0] is not None:
                raise ValueError("fails")
            process(frames, snapshot, lost, index, births)
        self.crops.process = failing
        self.perception.start()
        with self.assertLogs('modules.utils.stage', 'ERROR'):
            for t in (10.0, 10.1, 10.2):
                self.perception.submit(image_set(t))
                self.assertTrue(self.perception._stage.settle())
        self.assertEqual([(kind, round(t, 3)) for kind, t, _, _ in self.crops.heard], [('cut', 10.0), ('none', 10.1), ('cut', 10.2)])
        self.assertEqual((self.crops.indices, self.perception._stage.dropped), ([0, 1, 2], 1))

    def test_a_detector_that_fails_sends_the_set_no_second_time(self) -> None:
        detector = FakeDetector(self.crops)

        def fail(_image) -> None:
            raise ValueError("fails")
        detector.submit = fail
        self.perception = Perception(4, self.crops, FakePoses(), detector, BoxPredictor(self.settings))
        self.perception.start()
        with self.assertLogs('modules.perception.perception', 'ERROR'):
            self.perception.submit(image_set(10.0))
            self.assertTrue(self.perception._stage.settle())
        self.assertEqual((len(self.crops.heard), self.perception._stage.dropped), (1, 0))

    def test_the_detector_gets_each_image_after_the_crops_and_none_for_a_dropped_one(self) -> None:
        self.perception.stop()
        detector = FakeDetector(self.crops)
        self.perception = Perception(4, self.crops, FakePoses(), detector, BoxPredictor(self.settings))
        self.perception.set_tracklets({0: tracklet(0, 10.0)})
        self.crops.hold = threading.Event()
        self.perception.start()
        self.perception.submit(image_set(10.0))
        self.assertTrue(self.crops.held.wait(1.0))
        for t in (10.1, 10.2, 10.3):
            self.perception.submit(image_set(t))
        self.crops.hold.set()
        self.wait_for(4)
        end: float = time.perf_counter() + 1.0
        while len(detector.heard) < 3 and time.perf_counter() < end:
            time.sleep(0.001)
        time.sleep(0.02)
        self.assertEqual([(kind, round(t, 3), after) for kind, _, t, after in detector.heard],     # none for 10.1's None
                         [('run', 10.0, 1), ('run', 10.2, 3), ('run', 10.3, 4)])


class TestPoseSets(PerceptionCase):
    def test_the_producer_s_sets_go_on_with_their_captures_and_their_poses_to_the_pipeline(self) -> None:
        producer = FakePoses()
        perception = Perception(4, self.crops, producer, box_predictor=BoxPredictor(self.settings))
        heard: list[tuple] = []
        perception.add_pose_set_callback(lambda poses, timestamps: heard.append((poses, timestamps)))
        perception.add_frames_callback(heard.append)
        frames: FrameDict = {0: Frame(0, 0, 10.0)}
        producer._notify_pose_set_callbacks(frames, {0: 10.0})
        producer._notify_pose_set_callbacks({}, {0: 10.1})
        self.assertEqual(heard, [frames, (frames, {0: 10.0}), {}, ({}, {0: 10.1})])


if __name__ == '__main__':
    unittest.main()
