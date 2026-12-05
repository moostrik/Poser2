"""deep_flow's camera pipeline builds on a pipeline without a device, from the archives in the models folder, and hands
on what the app reads: the tracklets, the poses and the depth. On a depthai 3 install (`.venv`)."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.camera import CameraPoses
from modules.camera.oak4 import CameraPersonDetectorSettings, CameraPoseCropSettings

from apps.deep_flow.camera_pipeline import DeepFlowCameraPipeline

MODELS: Path = Path('data/models')
PIPELINE: str = 'apps.deep_flow.camera_pipeline'


class DeepFlowCameraPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera_pipeline = DeepFlowCameraPipeline(0, MODELS, CameraPersonDetectorSettings(), CameraPoseCropSettings(), 3)
        self.read: list = []            # each queue's callback
        self.depth = MagicMock()
        with patch(f'{PIPELINE}.output_queue', lambda output, callback: self.read.append(callback) or MagicMock()):
            self.camera_pipeline.open(MagicMock(), MagicMock(), 60.0, 0.0, MagicMock(), self.depth)

    def test_it_reads_the_tracklets_with_their_crop_lists_and_the_poses(self) -> None:
        slot_join, pose_gather = self.camera_pipeline.slot_join, self.camera_pipeline.pose_gather
        assert slot_join is not None and pose_gather is not None
        self.assertEqual(self.read, [slot_join.tracklets, slot_join.crops, pose_gather.poses])

    def test_its_neural_depth_goes_to_the_camera_s_depth_part(self) -> None:
        self.depth.link.assert_called_once()

    def test_a_pipeline_without_the_camera_s_depth_part_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, 'depth part'):
            self.camera_pipeline.open(MagicMock(), MagicMock(), 60.0, 0.0, MagicMock(), None)

    def test_poses_go_out_while_it_is_open(self) -> None:
        found: list[CameraPoses] = []
        self.camera_pipeline.add_poses_callback(found.append)
        self.camera_pipeline._emit_poses([], 1.0)
        self.camera_pipeline.close()
        self.camera_pipeline._emit_poses([], 2.0)
        self.assertEqual([(poses.timestamp, poses.straightened) for poses in found], [(1.0, True)])


if __name__ == '__main__':
    unittest.main()
