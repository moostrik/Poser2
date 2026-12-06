"""low_flow's perception settings: where it runs before the groups, the camera's groups, then the PC's, in the pipeline's
order, then the readout of its outputs; the camera is given no field of the PC's."""

import unittest

from apps.low_flow.settings import PerceptionDevice, Settings


class PerceptionSettingsTest(unittest.TestCase):
    def test_the_device_is_before_the_groups_and_the_pc_by_default(self) -> None:
        perception = Settings().setup.perception
        self.assertEqual(perception.device, PerceptionDevice.PC)
        names = list(perception.to_dict())
        self.assertLess(names.index('device'), names.index('camera_person_detector'))

    def test_the_groups_are_the_camera_s_then_the_pc_s_in_the_pipeline_s_order(self) -> None:
        self.assertEqual(list(Settings().setup.perception.children),
                         ['camera_person_detector', 'camera_pose_crop', 'person_detector', 'person_detector_runner', 'tracker',
                          'pose_detector', 'pose_detector_runner', 'person_segmenter', 'person_segmenter_runner',
                          'players', 'poses', 'masks', 'perception_frame_join'])

    def test_the_camera_s_groups_hold_no_field_of_the_pc_s(self) -> None:
        perception = Settings().setup.perception
        given = (perception.camera_person_detector, perception.camera_pose_crop)
        fields = {name for group in given for settings in (group, *group.children.values()) for name in settings.fields}
        self.assertFalse(fields & {'runtime', 'onnx_path', 'engine_path', 'verbose', 'interval', 'offset', 'enabled', 'resolution'})


if __name__ == '__main__':
    unittest.main()
