"""Whose poses the app runs with: the setting's, the PC's pose model where no recording is played; and what runs where for
each."""

import unittest

from apps.low_flow.pose.producer_type import camera_masks, camera_picks, detector_model, host_detects, model_chain, plays_poses, \
    reprojection_placement, running_producer_type
from apps.low_flow.settings import PoseProducerType, Settings
from modules.camera import ModelChain, ReprojectionPlacement
from modules.camera.oak4 import DetectorModel

LOGGER: str = 'apps.low_flow.pose.producer_type'


class ProducerTypeTest(unittest.TestCase):
    def test_the_setting_is_before_the_pose_model_s_and_the_pc_s_by_default(self) -> None:
        perception = Settings().setup.perception
        self.assertEqual(perception.pose_producer, PoseProducerType.PC)
        names = list(perception.to_dict())
        self.assertLess(names.index('pose_producer'), names.index('pose'))

    def test_the_perception_s_groups_are_in_the_pipeline_s_order(self) -> None:
        self.assertEqual(list(Settings().setup.perception.children),
                         ['person_detector', 'tracker', 'pose_crop', 'pose', 'pc', 'perception_frame_join'])
        self.assertEqual(list(Settings().setup.perception.pc.children),
                         ['person_detector', 'pose', 'segmentation_crop', 'segmentation', 'camera_segmentation'])

    def test_the_camera_s_arguments_hold_no_field_of_the_pc_s(self) -> None:
        perception = Settings().setup.perception
        given = (perception.person_detector, perception.tracker, perception.pose_crop, perception.pose)
        fields = {name for group in given for settings in (group, *group.children.values()) for name in settings.fields}
        self.assertFalse(fields & {'model_type', 'onnx_path', 'engine_path', 'verbose', 'interval', 'offset', 'enabled', 'resolution'})

    def test_in_a_replay_the_setting_s_runs(self) -> None:
        with self.assertNoLogs(LOGGER):
            for producer in PoseProducerType:
                self.assertEqual(running_producer_type(producer, replaying=True), producer)

    def test_live_recorded_runs_the_pc_s_pose_model_and_warns_once(self) -> None:
        with self.assertLogs(LOGGER, 'WARNING') as logs:
            self.assertEqual(running_producer_type(PoseProducerType.RECORDED, replaying=False), PoseProducerType.PC)
        self.assertEqual(len(logs.records), 1)
        with self.assertNoLogs(LOGGER):
            self.assertEqual(running_producer_type(PoseProducerType.PC, replaying=False), PoseProducerType.PC)


class PipelineTest(unittest.TestCase):
    def test_the_camera_s_poses_run_the_pipeline_on_the_camera(self) -> None:
        producer = PoseProducerType.CAMERA
        self.assertEqual((model_chain(producer), reprojection_placement(producer), host_detects(producer)),
                         (ModelChain.TWO_MODELS, ReprojectionPlacement.CAMERA, False))

    def test_the_pc_s_and_the_recording_s_run_it_on_the_pc(self) -> None:
        for producer in (PoseProducerType.PC, PoseProducerType.RECORDED):
            self.assertEqual((model_chain(producer), reprojection_placement(producer), host_detects(producer)),
                             (ModelChain.OFF, ReprojectionPlacement.PC, True))

    def test_the_camera_picks_with_its_poses_live_and_fed(self) -> None:
        picking = [(producer, replaying) for producer in PoseProducerType for replaying in (False, True)
                   if camera_picks(producer, replaying)]
        self.assertEqual(picking, [(PoseProducerType.CAMERA, False)])

    def test_a_replay_of_the_camera_s_poses_plays_the_recording_s_on_its_tracklets(self) -> None:
        self.assertEqual([plays_poses(producer, True) for producer in PoseProducerType], [False, True, True])
        self.assertFalse(plays_poses(PoseProducerType.CAMERA, False))
        self.assertFalse(host_detects(PoseProducerType.CAMERA))

    def test_the_camera_s_poses_bring_its_masks_live_and_fed(self) -> None:
        masked = [(producer, replaying) for producer in PoseProducerType for replaying in (False, True)
                  if camera_masks(producer, replaying)]
        self.assertEqual(masked, [(PoseProducerType.CAMERA, False)])
        self.assertEqual([detector_model(producer) for producer in PoseProducerType],
                         [DetectorModel.YOLOV8N, DetectorModel.YOLOV8N, DetectorModel.YOLO26N_SEG])


if __name__ == '__main__':
    unittest.main()
