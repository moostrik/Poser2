"""low_flow's perception settings: where it runs, then one group per pipeline, the camera's then the PC's, then the
perception frame join; the camera's group holds no field of the PC's."""

import unittest

from apps.low_flow.settings import PerceptionDevice, Settings


class PerceptionSettingsTest(unittest.TestCase):
    def test_the_device_is_before_the_groups_and_the_pc_by_default(self) -> None:
        perception = Settings().setup.perception
        self.assertEqual(perception.device, PerceptionDevice.PC)
        names = list(perception.to_dict())
        self.assertLess(names.index('device'), names.index('camera'))

    def test_one_group_per_pipeline_then_the_join(self) -> None:
        self.assertEqual(list(Settings().setup.perception.children), ['camera', 'pc', 'perception_frame_join'])

    def test_each_pipeline_s_groups_in_its_order(self) -> None:
        perception = Settings().setup.perception
        self.assertEqual(list(perception.camera.children), ['person_detector', 'pose_crop', 'players', 'poses', 'masks'])
        self.assertEqual(list(perception.pc.children),
                         ['person_detector', 'person_detector_runner', 'tracker', 'pose_detector', 'pose_detector_runner',
                          'person_segmenter', 'person_segmenter_runner', 'players', 'poses', 'masks'])

    def test_the_camera_s_group_holds_no_field_of_the_pc_s(self) -> None:
        camera = Settings().setup.perception.camera
        fields = {name for group in (camera, *camera.children.values())
                  for settings in (group, *group.children.values()) for name in settings.fields}
        self.assertFalse(fields & {'runtime', 'onnx_path', 'engine_path', 'verbose', 'interval', 'offset', 'enabled', 'resolution'})


if __name__ == '__main__':
    unittest.main()
