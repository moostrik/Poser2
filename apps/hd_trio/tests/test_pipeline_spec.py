"""HD Trio's pipeline declaration builds: the stages, their ids, and RAW takes perception's poses as they come."""

import unittest

from modules.pose import nodes, BBox, Frame, FrameDict, configure_features
from modules.pose.pipeline import PosePipeline, PosePipelineSettings
from modules.perception import PoseDetectorModel
from modules.utils import Rect

from apps.hd_trio.pose.pipeline import pipeline_spec
from apps.hd_trio.settings import Settings, Stage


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
        self.pipeline = PosePipeline(PosePipelineSettings(), pipeline_spec(self.settings.setup.pose, self.source, PoseDetectorModel.RTMPOSE_L.card.aspect_ratio,
                                                                                   nodes.SimilarityResultHold()))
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


if __name__ == "__main__":
    unittest.main()
