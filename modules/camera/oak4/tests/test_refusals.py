"""The OAK4 refuses a mode its frame has not; a camera without IR lights has no IR stage. Runs without a device, on a
depthai 3 install."""

import unittest
from unittest.mock import MagicMock

from modules.camera import CameraResolution, ModelChain, ReprojectionPlacement
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.settings import Oak4CameraSettings


class RefusalTest(unittest.TestCase):
    def test_a_grey_frame_refuses_a_color_only_mode(self) -> None:
        for field in ('resolution', 'ethernet_resolution'):
            settings = Oak4CameraSettings(device_id='A', color=False, reprojection_placement=ReprojectionPlacement.DEVICE)
            setattr(settings, field, CameraResolution.P1080)
            with self.assertRaisesRegex(ValueError, 'OAK4 A: resolution P1080 is not built for a mono camera'):
                Camera(settings)

    def test_the_two_model_chain_refuses_an_app_without_a_per_camera_tracker(self) -> None:
        with self.assertRaisesRegex(ValueError, 'TWO_MODELS picks its players'):
            Camera(Oak4CameraSettings(device_id='A', model_chain=ModelChain.TWO_MODELS))

    def test_a_camera_without_ir_lights_has_no_ir_stage(self) -> None:
        for drivers, staged in (([], False), ([('LM3644', 2, 0x63)], True)):
            settings = Oak4CameraSettings(device_id='A')
            settings.ir_lights.flood_light = 1.0
            camera = Camera(settings)
            camera.device = MagicMock()
            camera.device.getIrDrivers.return_value = drivers
            outputs = MagicMock()
            outputs.depth_config = outputs.gates = None
            camera._setup_queues(outputs)
            self.assertEqual(camera.ir_lights is not None, staged)
            self.assertEqual(camera.device.setIrFloodLightIntensity.called, staged)


if __name__ == '__main__':
    unittest.main()
