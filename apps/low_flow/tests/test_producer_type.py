"""Whose poses the app runs with: the setting's, the PC's pose model where no recording is played."""

import unittest

from apps.low_flow.pose.producer_type import camera_picks, require_camera_poses, running_producer_type
from apps.low_flow.settings import PoseProducerType, Settings
from modules.camera import ModelChain

LOGGER: str = 'apps.low_flow.pose.producer_type'


class ProducerTypeTest(unittest.TestCase):
    def test_the_setting_is_before_the_pose_model_s_and_the_pc_s_by_default(self) -> None:
        pose = Settings().setup.pose
        self.assertEqual(pose.pose_producer, PoseProducerType.PC)
        names = list(pose.to_dict())
        self.assertEqual(names.index('pose_producer') + 1, names.index('pose'))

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


class CameraPicksTest(unittest.TestCase):
    def test_only_with_the_poses_of_the_two_model_chain_live_and_fed(self) -> None:
        picking = [(producer, replaying, chain) for producer in PoseProducerType for replaying in (False, True)
                   for chain in ModelChain if camera_picks(producer, replaying, chain)]
        self.assertEqual(picking, [(PoseProducerType.CAMERA, False, ModelChain.TWO_MODELS)])


class RequireCameraPosesTest(unittest.TestCase):
    def test_the_camera_s_poses_need_a_pose_chain_live_and_fed(self) -> None:
        for chain in (ModelChain.OFF, ModelChain.DETECTOR):
            with self.assertRaisesRegex(ValueError, f'pose_producer CAMERA.*model_chain {chain.name}.*ONE_MODEL or TWO_MODELS'):
                require_camera_poses(PoseProducerType.CAMERA, False, chain, False)
        for chain in (ModelChain.ONE_MODEL, ModelChain.TWO_MODELS):
            require_camera_poses(PoseProducerType.CAMERA, False, chain, False)

    def test_a_replay_on_the_pc_asks_no_model_chain(self) -> None:
        for chain in ModelChain:
            require_camera_poses(PoseProducerType.CAMERA, True, chain, False)

    def test_the_camera_s_poses_beside_the_pc_detector_are_refused(self) -> None:
        for replaying in (False, True):
            with self.assertRaisesRegex(ValueError, 'pose_producer CAMERA.*person_detector.enabled'):
                require_camera_poses(PoseProducerType.CAMERA, replaying, ModelChain.ONE_MODEL, True)

    def test_another_producer_takes_any_chain_and_the_pc_detector(self) -> None:
        for producer in (PoseProducerType.PC, PoseProducerType.RECORDED):
            for chain in ModelChain:
                require_camera_poses(producer, False, chain, True)


if __name__ == '__main__':
    unittest.main()
