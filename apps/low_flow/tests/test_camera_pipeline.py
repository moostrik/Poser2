"""low_flow's camera pipeline builds on a pipeline without a device, from the archives in the models folder, and hands
on what the app reads: the tracklets, the poses and the masks. On a depthai 3 install (`.venv`)."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.camera import CameraMasks, CameraPoses
from modules.camera.oak4 import CameraPersonDetectorSettings, CameraPoseCropSettings

from apps.low_flow.camera_pipeline import LowFlowCameraPipeline

MODELS: Path = Path('data/models')
PIPELINE: str = 'apps.low_flow.camera_pipeline'


class LowFlowCameraPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera_pipeline = LowFlowCameraPipeline(0, MODELS, CameraPersonDetectorSettings(), CameraPoseCropSettings(), 3)
        self.read: list = []            # each queue's callback
        with patch(f'{PIPELINE}.output_queue', lambda output, callback: self.read.append(callback) or MagicMock()):
            self.camera_pipeline.open(MagicMock(), MagicMock(), 60.0, 0.0, MagicMock(), None)

    def test_it_reads_the_tracklets_with_their_crop_lists_the_poses_and_the_masks(self) -> None:
        pipeline = self.camera_pipeline
        assert pipeline.slot_join is not None and pipeline.pose_gather is not None and pipeline.player_masks is not None
        self.assertEqual(self.read, [pipeline.slot_join.tracklets, pipeline.slot_join.crops, pipeline.pose_gather.poses,
                                     pipeline.player_masks.masks])

    def test_poses_and_masks_go_out_while_it_is_open(self) -> None:
        found: list[CameraPoses | CameraMasks] = []
        self.camera_pipeline.add_poses_callback(found.append)
        self.camera_pipeline.add_masks_callback(found.append)
        self.camera_pipeline._emit_poses([], 1.0)
        self.camera_pipeline._emit_masks(1.0, None, frozenset())
        self.camera_pipeline.close()
        self.camera_pipeline._emit_poses([], 2.0)
        self.camera_pipeline._emit_masks(2.0, None, frozenset())
        self.assertEqual([(type(each).__name__, each.timestamp, each.straightened) for each in found],
                         [('CameraPoses', 1.0, True), ('CameraMasks', 1.0, True)])


if __name__ == '__main__':
    unittest.main()
