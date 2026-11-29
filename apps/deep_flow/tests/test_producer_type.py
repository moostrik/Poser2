"""Whose poses the app runs with: the setting's, the PC's pose model where no recording is played."""

import unittest

from apps.deep_flow.pose.producer_type import running_producer_type
from apps.deep_flow.settings import PoseProducerType, Settings

LOGGER: str = 'apps.deep_flow.pose.producer_type'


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


if __name__ == '__main__':
    unittest.main()
