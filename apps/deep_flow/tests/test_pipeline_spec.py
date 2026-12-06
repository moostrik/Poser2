"""Deep Flow's pipeline declaration builds: the stages, their ids, and RAW takes perception's poses as they come."""

import unittest

import numpy as np

from modules.pose import Angles, AngleVelocity, BBox, Frame, FrameDict, ImagePoints2D, Points2D, configure_features
from modules.pose.pipeline import Domain, PosePipeline, PosePipelineSettings
from modules.perception import PoseDetectorModel
from modules.utils import Rect

from apps.deep_flow.pose.pipeline import pipeline_spec
from apps.deep_flow.settings import Settings, Stage


class _Source:
    """Perception, as the pipeline sees it: it pushes poses."""

    def __init__(self, track_ids: list[int]) -> None:
        self.track_ids = track_ids
        self._callbacks: list = []

    def add_frames_callback(self, callback) -> None:
        self._callbacks.append(callback)

    def emit(self, frames: FrameDict) -> None:
        for callback in self._callbacks:
            callback(frames)


class PipelineSpecTest(unittest.TestCase):

    def setUp(self) -> None:
        self.settings = Settings()
        self.players = self.settings.setup.max_players
        configure_features(self.players)                     # the track features' width, as main.py sets it
        self.source = _Source(list(range(self.players)))
        self.pipeline = PosePipeline(PosePipelineSettings(), pipeline_spec(self.settings.setup.pose, self.source,
                                                                                   PoseDetectorModel.RTMPOSE_L.card.aspect_ratio))
        self.pipeline.start()
        self.addCleanup(self.pipeline.stop)

    def test_the_stages_are_the_apps_in_order(self) -> None:
        self.assertEqual(self.pipeline.stages, list(Stage))
        for stage in Stage:
            self.pipeline.window(stage)
            self.assertEqual(self.pipeline.track_ids(stage), list(range(self.players)))

    def test_raw_takes_the_poses_as_perception_hands_them_on(self) -> None:
        raw: list[FrameDict] = []
        self.pipeline.add_frames_callback(Stage.RAW, raw.append)
        box = Rect(0.1, 0.1, 0.3, 0.8)
        self.source.emit({0: Frame(0, 0, 0.0, features={BBox: BBox.from_rect(box)})})
        self.assertTrue(self.pipeline.settle())
        got = raw[0][0][BBox].to_rect()                         # no box step before or in RAW
        for a, b in zip((got.x, got.y, got.width, got.height), (box.x, box.y, box.width, box.height)):
            self.assertAlmostEqual(a, b, places=6)

    def test_a_tick_shows_the_estimated_points_in_its_box_with_angles_read_from_them(self) -> None:
        lerp: list[FrameDict] = []
        self.pipeline.add_frames_callback(Stage.LERP, lerp.append)
        box = Rect(0.1, 0.1, 0.3, 0.8)
        scores = np.ones(len(_STANDING), dtype=np.float32)
        for i in range(5):                                      # a standing player, 25 poses a second
            features = {BBox: BBox.from_rect(box), Points2D: Points2D(_STANDING.copy(), scores.copy())}
            self.source.emit({0: Frame(0, 0, 10.0 + 0.04 * i, features=features)})
            self.assertTrue(self.pipeline.settle())
        self.pipeline.update(Domain.OUTPUT, 10.19)
        pose = lerp[-1][0]
        self.assertEqual(pose.timestamp, 10.19)
        self.assertEqual(pose[Points2D].valid_count, len(_STANDING))
        np.testing.assert_allclose(pose[Points2D].values, _STANDING, atol=1e-4)
        np.testing.assert_allclose(pose[Points2D].to_image(pose[BBox].to_rect()).values, pose[ImagePoints2D].values, atol=1e-5)
        self.assertEqual(pose[Angles].valid_count, len(pose[Angles]))
        self.assertEqual(pose[AngleVelocity].valid_count, len(pose[AngleVelocity]))
        np.testing.assert_allclose(pose[AngleVelocity].values, 0.0, atol=1e-3)

    def test_a_tick_carries_the_newest_poses_box(self) -> None:
        lerp: list[FrameDict] = []
        self.pipeline.add_frames_callback(Stage.LERP, lerp.append)
        scores = np.ones(len(_STANDING), dtype=np.float32)
        box = Rect(0.1, 0.1, 0.3, 0.8)
        for i in range(5):                                      # the box walks right, 25 poses a second
            box = Rect(0.1 + 0.02 * i, 0.1, 0.3, 0.8)
            features = {BBox: BBox.from_rect(box), Points2D: Points2D(_STANDING.copy(), scores.copy())}
            self.source.emit({0: Frame(0, 0, 10.0 + 0.04 * i, features=features)})
            self.assertTrue(self.pipeline.settle())
        self.pipeline.update(Domain.OUTPUT, 10.19)
        got = lerp[-1][0][BBox].to_rect()                       # the box is not carried to the tick's time
        for a, b in zip((got.x, got.y, got.width, got.height), (box.x, box.y, box.width, box.height)):
            self.assertAlmostEqual(a, b, places=6)

    def test_a_tick_carries_points_that_are_not_measured_and_holds_nothing_once_they_are_lost(self) -> None:
        lerp: list[FrameDict] = []
        self.pipeline.add_frames_callback(Stage.LERP, lerp.append)
        box = Rect(0.1, 0.1, 0.3, 0.8)
        scores = np.ones(len(_STANDING), dtype=np.float32)

        def emit(i: int, measured: bool) -> Frame:
            features: dict = {BBox: BBox.from_rect(box)}
            if measured:
                features[Points2D] = Points2D(_STANDING.copy(), scores.copy())
            self.source.emit({0: Frame(0, 0, 10.0 + 0.04 * i, features=features)})
            self.assertTrue(self.pipeline.settle())
            self.pipeline.update(Domain.OUTPUT, 10.0 + 0.04 * i + 0.03)
            return lerp[-1][0]

        for i in range(25):
            emit(i, True)
        carried = emit(25, False)                               # not measured on this pose: the tick shows them
        self.assertEqual(carried[Points2D].valid_count, len(_STANDING))
        self.assertEqual(carried[Angles].valid_count, len(carried[Angles]))
        self.assertTrue(np.all(carried[Points2D].scores > 0.0))
        lost = carried
        for i in range(26, 26 + 150):                           # 6 s on: the estimator has lost them
            lost = emit(i, False)
        for feature in (Points2D, Angles, AngleVelocity):
            self.assertEqual(lost[feature].valid_count, 0, feature.__name__)
            self.assertTrue(np.all(lost[feature].scores == 0.0), feature.__name__)


# A standing figure facing the camera, in its box: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
_STANDING = np.array([
    (0.50, 0.12), (0.47, 0.10), (0.53, 0.10), (0.44, 0.11), (0.56, 0.11), (0.40, 0.25), (0.60, 0.25),
    (0.38, 0.40), (0.62, 0.40), (0.37, 0.53), (0.63, 0.53), (0.44, 0.55), (0.56, 0.55), (0.44, 0.72),
    (0.56, 0.72), (0.44, 0.88), (0.56, 0.88),
], dtype=np.float32)


if __name__ == "__main__":
    unittest.main()
