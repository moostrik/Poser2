"""The OAK4 refuses a sensor group that is not a color one and an app without what a model pipeline runs by; a camera without IR
lights, or without their settings, has no IR stage. Runs without a device, on a depthai 3 install."""

import unittest
from unittest.mock import MagicMock

from modules.camera import ReprojectionPlacement
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.models import ModelPipeline
from modules.camera.oak4.sensor import DepthModel
from modules.camera.oak4.settings import Oak4CameraSettings
from modules.camera.oak_device import IrLightSettings, SensorSettings
from modules.settings import Group


class _MonoCameraSettings(Oak4CameraSettings):
    """An OAK4 asked for mono video: a sensor group that is not a color one."""
    sensor: Group[SensorSettings] = Group(SensorSettings)


class RefusalTest(unittest.TestCase):
    def test_a_sensor_group_that_is_not_a_color_one_refuses_at_open(self) -> None:
        camera = Camera(_MonoCameraSettings(device_id='A'), reprojection_placement=ReprojectionPlacement.CAMERA)
        with self.assertLogs('modules.camera.oak4.camera', 'ERROR') as logs:
            self.assertFalse(camera._open())
        self.assertIn('mono video is not built on the OAK4', logs.output[0])
        self.assertTrue(camera.stop_event.is_set())

    def test_a_model_pipeline_refuses_an_app_without_what_it_runs_by(self) -> None:
        settings, pose_pipeline = Oak4CameraSettings(device_id='A'), ModelPipeline.POSES_L
        for model_pipeline in (ModelPipeline.PERSONS, pose_pipeline):
            with self.assertRaisesRegex(ValueError, f'{model_pipeline.name} takes the thresholds of a detector'):
                Camera(settings, model_pipeline=model_pipeline)
        with self.assertRaisesRegex(ValueError, 'POSES_L picks and cuts its players'):
            Camera(settings, model_pipeline=pose_pipeline, detector=MagicMock())

    def test_depth_refuses_an_app_without_its_filters(self) -> None:
        with self.assertRaisesRegex(ValueError, 'NEURAL_480 takes the filters of a depth group'):
            Camera(Oak4CameraSettings(device_id='A'), depth_model=DepthModel.NEURAL_480)

    def test_a_pose_pipeline_refuses_frames_that_are_not_straight(self) -> None:
        with self.assertRaisesRegex(ValueError, 'POSES_MASKS_M with reprojection_placement PC'):
            Camera(Oak4CameraSettings(device_id='A'), model_pipeline=ModelPipeline.POSES_MASKS_M, detector=MagicMock(),
                   crop=MagicMock())

    def test_a_camera_without_ir_lights_or_their_settings_has_no_ir_stage(self) -> None:
        lit: list[tuple[list[tuple[str, int, int]], bool, bool]] = [
            ([], True, False), ([('LM3644', 2, 0x63)], True, True), ([('LM3644', 2, 0x63)], False, False)]
        for drivers, with_settings, staged in lit:
            ir_lights = IrLightSettings(flood_light=1.0) if with_settings else None
            camera = Camera(Oak4CameraSettings(device_id='A'), ir_lights=ir_lights)
            camera.device = MagicMock()
            camera.device.getIrDrivers.return_value = drivers
            outputs = MagicMock()
            outputs.depth_config = outputs.model_pipeline = None
            camera._setup_queues(outputs)
            self.assertEqual(camera.ir_lights is not None, staged)
            self.assertEqual(camera.device.setIrFloodLightIntensity.called, staged)


if __name__ == '__main__':
    unittest.main()
