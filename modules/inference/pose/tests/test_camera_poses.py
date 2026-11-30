"""The camera's poses: each pose of the crop step with the keypoints its camera found for its player in its own capture,
in the box it was cut at; sets in order, each whole; without a GPU and a camera."""

import unittest
from dataclasses import replace

import numpy as np

from modules.camera import CameraTracklet, CameraTracklets, TrackingStatus
from modules.inference import CameraPoses, CameraPosesSettings
from modules.inference.pose.camera_poses import WAITING
from modules.inference.preprocessing.crop import Image
from modules.pose import BBox, Frame, FrameDict, Points2D, has_points
from modules.tracker import PerCamTracker, PerCamTrackerSettings, Tracklet
from modules.utils import Rect

SIZE: tuple[int, int] = (1000, 800)                 # a 5:4 image
BOX: Rect = Rect(0.2, 0.1, 0.6, 1.0)                # the padded window the crop step cut, past the image's bottom
TRACKED: TrackingStatus = TrackingStatus.TRACKED


def keypoints(x: float = 0.5, y: float = 0.6, score: float = 0.9) -> np.ndarray:
    return np.full((17, 3), (x, y, score), dtype=np.float32)


def tracklet(device_id: int, points: np.ndarray | None, status: TrackingStatus = TRACKED, cam_id: int = 0) -> CameraTracklet:
    return CameraTracklet(cam_id=cam_id, id=device_id, status=status, roi=Rect(0.3, 0.2, 0.4, 0.8), age=10, timestamp=0.0,
                          keypoints=points)


def message(timestamp: float, *tracklets: CameraTracklet, cam_id: int = 0) -> CameraTracklets:
    return CameraTracklets(cam_id, timestamp, list(tracklets), straightened=True)


def player(track_id: int, device_id: int, cam_id: int = 0) -> Tracklet[None]:
    return Tracklet(cam_id=cam_id, track_id=track_id, device_id=device_id, timestamp=0.0, created_at=0.0, last_active=0.0)


def cut(timestamp: float, *track_ids: int, cam_id: int = 0, cropped: bool = True) -> tuple[FrameDict, dict[int, Image], dict[int, float]]:
    """The crop step's poses of an image, each with its crop, or None where its image was dropped, and
    the image's capture time."""
    crop: object = object() if cropped else None
    poses = {t: Frame(t, cam_id, timestamp, {BBox: BBox.from_rect(BOX)}) for t in track_ids}
    return poses, {t: Image(crop=crop) for t in track_ids}, {cam_id: timestamp}      # pyright: ignore[reportArgumentType]


class CameraPosesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = CameraPosesSettings()
        self.join = CameraPoses(self.settings)
        self.out: list[FrameDict] = []
        self.timestamps: list[dict[int, float]] = []

        def on_set(poses: FrameDict, timestamps: dict[int, float]) -> None:
            self.out.append(poses)
            self.timestamps.append(timestamps)
        self.join.add_pose_set_callback(on_set)
        self.join.start()
        self.join.set_tracklets({0: player(0, 7)})

    def tearDown(self) -> None:
        self.join.stop()

    def stamps(self) -> list[list[float]]:
        self.join.settle()
        return [[pose.timestamp for pose in frames.values()] for frames in self.out]

    def points(self) -> list[bool]:
        """Of each set's poses, all whether they have points."""
        self.join.settle()
        return [has_points(pose) for frames in self.out for pose in frames.values()]

    def test_a_keypoint_lands_where_it_is_in_the_crop(self) -> None:
        points = keypoints()
        points[0, :2] = (500 / SIZE[0], 480 / SIZE[1])          # pixel (500, 480): the crop holds columns 200 to 800, rows 80 to 880
        points[1, :2] = (np.nan, np.nan)
        self.join.submit_cam_tracklets(message(1.0, tracklet(7, points)))
        self.join.submit(*cut(1.0, 0))
        self.join.settle()
        pose = self.out[0][0]
        found = pose[Points2D]
        np.testing.assert_allclose(found.values[0], ((500 - 200) / 600, (480 - 80) / 800), atol=1e-5)
        self.assertAlmostEqual(float(found.scores[0]), 0.9, places=5)
        self.assertTrue(np.isnan(found.values[1]).all() and found.scores[1] == 0.0)
        box = pose[BBox].to_rect()
        np.testing.assert_allclose([box.x, box.y, box.width, box.height], [BOX.x, BOX.y, BOX.width, BOX.height], atol=1e-5)

    def test_a_pose_waits_for_its_own_capture_s_keypoints(self) -> None:
        self.join.submit_cam_tracklets(message(0.9, tracklet(7, keypoints(0.2))))
        self.join.submit(*cut(1.0, 0))
        self.assertEqual(self.stamps(), [])
        self.join.submit_cam_tracklets(message(1.0, tracklet(7, keypoints(0.5))))
        self.assertEqual(self.points(), [True])
        self.assertAlmostEqual(float(self.out[0][0][Points2D].values[0, 0]), 0.5, places=5)

    def test_a_later_message_says_a_pose_s_own_never_comes(self) -> None:
        self.join.submit(*cut(1.0, 0))
        self.join.submit_cam_tracklets(message(1.02, tracklet(7, keypoints())))
        self.assertEqual(self.points(), [False])

    def test_a_lost_player_s_keypoints_go_on(self) -> None:
        self.join.submit(*cut(1.0, 0))
        self.join.submit_cam_tracklets(message(1.0, tracklet(7, keypoints(), TrackingStatus.LOST)))
        self.assertEqual(self.points(), [True])

    def test_where_the_camera_names_slots_a_pose_takes_its_slot_s_also_without_its_image(self) -> None:
        self.join.submit(*cut(1.0, 1, cropped=False))
        mine, other = (replace(tracklet(device_id, keypoints(x)), track_id=slot) for device_id, slot, x in ((9, 1, 0.5), (8, 0, 0.2)))
        self.join.submit_cam_tracklets(message(1.0, other, mine))
        self.assertEqual(self.points(), [True])
        self.assertAlmostEqual(float(self.out[0][1][Points2D].values[0, 0]), 0.5, places=5)

    def test_a_pose_without_a_box_takes_no_points(self) -> None:
        self.join.submit({0: Frame(0, 0, 1.0)}, {0: Image(crop=None)}, {0: 1.0})
        self.join.submit_cam_tracklets(message(1.0, replace(tracklet(7, keypoints()), track_id=0)))
        self.assertEqual(self.points(), [False])
        self.assertEqual(float(self.out[0][0][Points2D].scores.max()), 0.0)

    def test_a_player_without_keypoints_goes_on_with_nan_points_in_order(self) -> None:
        cases: list[CameraTracklets] = [message(1.0, tracklet(7, None, TrackingStatus.LOST)),
                                        message(2.0, tracklet(8, keypoints())),
                                        message(3.0, tracklet(7, None)),
                                        message(4.0)]
        for case in cases:
            self.join.submit(*cut(case.timestamp, 0))
        self.join.submit(*cut(5.0, 0, cropped=False))               # its image was dropped, or its box NaN
        self.join.submit(*cut(6.0, 1))                              # no player of the tracker's
        self.join.submit({}, {}, {0: 6.5})
        self.join.submit(*cut(7.0, 0))
        for case in cases + [message(t, tracklet(7, keypoints())) for t in (5.0, 6.0, 7.0)]:
            self.join.submit_cam_tracklets(case)
        self.assertEqual(self.stamps(), [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [], [7.0]])
        self.assertEqual(self.points(), [False] * 6 + [True])
        self.assertTrue(np.isnan(self.out[0][0][Points2D].values).all())
        self.assertEqual(self.settings.dropped, 0)

    def test_an_empty_set_goes_on_in_its_place(self) -> None:
        self.join.submit(*cut(1.0, 0))
        self.join.submit({}, {}, {0: 1.02})
        self.assertEqual(self.stamps(), [])
        self.join.submit_cam_tracklets(message(1.0, tracklet(7, keypoints())))
        self.assertEqual(self.stamps(), [[1.0], []])
        self.assertEqual(self.timestamps, [{0: 1.0}, {0: 1.02}])    # it names its image

    def test_a_device_id_reused_while_the_pose_waits_gives_it_no_other_player_s_points(self) -> None:
        self.join.submit(*cut(1.0, 0))
        self.join.set_tracklets({0: player(0, 8)})                  # another player on the slot, whom the device calls 8
        self.join.submit_cam_tracklets(message(1.0, tracklet(8, keypoints())))
        self.assertEqual(self.points(), [False])

    def test_after_a_lost_id_its_poses_are_nan_until_lost_timeout_ends_it(self) -> None:
        settings = PerCamTrackerSettings()
        tracker = PerCamTracker(settings, 1, 1)
        tracker.add_tracklet_callback(self.join.set_tracklets)
        held: list[set[int]] = []
        tracker.add_tracklet_callback(lambda players: held.append(set(players)))
        times: list[float] = [0.1 * n for n in range(24)]
        for t in times:
            found = [CameraTracklet(0, 7, TRACKED, Rect(0.4, 0.2, 0.2, 0.8), 10, t, keypoints())]
            if t > 0.15:                                            # the device loses 7 and calls the player 8
                found = [replace(found[0], status=TrackingStatus.LOST, keypoints=None), replace(found[0], id=8)]
            tracker._add_tracklet([Tracklet.from_camera(tracklet) for tracklet in found])
            tracker._update_and_notify(t)
            self.join.submit(*cut(t, 0))
            self.join.submit_cam_tracklets(message(t, *found))
        pointed = self.points()
        self.assertEqual(pointed[:2], [True, True])
        ended: int = next(n for n, t in enumerate(times) if t - 0.1 > settings.lost_timeout)
        self.assertFalse(any(pointed[2:ended + 1]))                 # until the tracker takes the new id
        self.assertTrue(pointed[ended + 1])
        self.assertTrue(all(players == {0} for players in held))

    def test_a_set_of_two_cameras_goes_on_whole(self) -> None:
        self.join.set_tracklets({0: player(0, 7), 1: player(1, 7, cam_id=1)})
        poses, crops, captured = cut(1.0, 0)
        others, other_crops, other_captured = cut(1.01, 1, cam_id=1)
        self.join.submit(poses | others, crops | other_crops, captured | other_captured)
        self.join.submit_cam_tracklets(message(1.0, tracklet(7, keypoints())))
        self.assertEqual(self.stamps(), [])
        self.join.submit_cam_tracklets(message(1.01, tracklet(7, keypoints(), cam_id=1), cam_id=1))
        self.assertEqual(self.stamps(), [[1.0, 1.01]])
        self.assertEqual(self.points(), [True, True])

    def test_past_the_bound_the_oldest_goes_on_without_points_and_is_counted(self) -> None:
        for n in range(WAITING + 2):
            self.join.submit(*cut(float(n), 0))
        self.assertEqual(self.stamps(), [[0.0], [1.0]])
        self.assertEqual(self.points(), [False, False])
        self.assertEqual(self.settings.dropped, 2)


if __name__ == '__main__':
    unittest.main()
