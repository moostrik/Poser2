"""The OAK4 refuses at open, naming them, the settings it has no stage for: a mode its frame has not, IR lights on a
camera without them. Runs without a device, on a depthai 3 install."""

import unittest
from unittest.mock import MagicMock, patch

from modules.camera import CameraResolution, ReprojectionPlacement
from modules.camera.oak4 import camera as oak4_camera
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.settings import Oak4CameraSettings


class RefusalTest(unittest.TestCase):
    def test_a_grey_frame_refuses_a_color_only_mode(self) -> None:
        for field in ('resolution', 'ethernet_resolution'):
            settings = Oak4CameraSettings(device_id='A', color=False, reprojection_placement=ReprojectionPlacement.DEVICE)
            setattr(settings, field, CameraResolution.P1080)
            with self.assertRaisesRegex(ValueError, 'OAK4 A: resolution P1080 is not built for a mono camera'):
                Camera(settings)

    def test_set_ir_lights_on_a_camera_without_them_do_not_open(self) -> None:
        settings = Oak4CameraSettings(device_id='A')
        settings.ir_lights.flood_light = 1.0
        device = MagicMock()
        device.getIrDrivers.return_value = []
        camera = Camera(settings)
        with patch.object(oak4_camera, 'get_device_list', return_value=['A']), \
                patch.object(oak4_camera, 'find_device', return_value=MagicMock()), \
                patch.object(oak4_camera, 'link_resolution', return_value=CameraResolution.P800), \
                patch.object(oak4_camera.dai, 'Device', MagicMock(return_value=device)):
            with self.assertLogs('modules.camera.oak4.camera', 'ERROR'):
                self.assertFalse(camera._open())
        self.assertIsNone(camera.device)
        self.assertTrue(camera.stop_event.is_set())        # no retry: the settings file must change


if __name__ == '__main__':
    unittest.main()
