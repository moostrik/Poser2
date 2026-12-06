"""The OAK4 refuses a sensor group that is not a color one; a camera without IR lights, or without their settings, has
no IR stage. Runs without a device, on a depthai 3 install."""

import unittest
from unittest.mock import MagicMock

from modules.camera.oak4.camera import Camera
from modules.camera.oak4.settings import Oak4CameraSettings, Oak4DeviceSettings, Oak4ReprojectionSettings
from modules.camera.oak_device import IrLightSettings, SensorSettings
from modules.settings import Group


class _MonoCameraSettings(Oak4CameraSettings):
    """An OAK4 asked for mono video: a sensor group that is not a color one."""
    sensor: Group[SensorSettings] = Group(SensorSettings)


class RefusalTest(unittest.TestCase):
    def test_a_sensor_group_that_is_not_a_color_one_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, 'mono video is not built'):
            Camera(_MonoCameraSettings(), device=Oak4DeviceSettings(device_id='A'), reprojection=Oak4ReprojectionSettings())

    def test_a_camera_without_ir_lights_or_their_settings_has_no_ir_stage(self) -> None:
        lit: list[tuple[list[tuple[str, int, int]], bool, bool]] = [
            ([], True, False), ([('LM3644', 2, 0x63)], True, True), ([('LM3644', 2, 0x63)], False, False)]
        for drivers, with_settings, staged in lit:
            ir_lights = IrLightSettings(flood_light=1.0) if with_settings else None
            camera = Camera(Oak4CameraSettings(), ir_lights=ir_lights, device=Oak4DeviceSettings(device_id='A'), reprojection=Oak4ReprojectionSettings())
            camera.device = MagicMock()
            camera.device.getIrDrivers.return_value = drivers
            camera._setup_queues(MagicMock(), MagicMock(), MagicMock(), None, None)
            self.assertEqual(camera.ir_lights is not None, staged)
            self.assertEqual(camera.device.setIrFloodLightIntensity.called, staged)


if __name__ == '__main__':
    unittest.main()
