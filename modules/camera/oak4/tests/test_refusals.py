"""A camera without IR lights, or without their settings, has no IR stage. Runs without a device, on a depthai 3
install."""

import unittest
from unittest.mock import MagicMock

from modules.camera import CameraSettings, ImuSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.settings import Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak_device import IrLightSettings


class RefusalTest(unittest.TestCase):
    def test_a_camera_without_ir_lights_or_their_settings_has_no_ir_stage(self) -> None:
        lit: list[tuple[list[tuple[str, int, int]], bool, bool]] = [
            ([], True, False), ([('LM3644', 2, 0x63)], True, True), ([('LM3644', 2, 0x63)], False, False)]
        for drivers, with_settings, staged in lit:
            ir_lights = IrLightSettings(flood_light=1.0) if with_settings else None
            camera = Camera(CameraSettings(), ir_lights=ir_lights, device=Oak4DeviceSettings(device_id='A'), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
            camera.device = MagicMock()
            camera.device.getIrDrivers.return_value = drivers
            camera._setup_queues(MagicMock(), MagicMock(), MagicMock(), None, None)
            self.assertEqual(camera.ir_lights is not None, staged)
            self.assertEqual(camera.device.setIrFloodLightIntensity.called, staged)


if __name__ == '__main__':
    unittest.main()
