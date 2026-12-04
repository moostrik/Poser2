"""A camera's settings: each part's group carries its own readings beside its settings, and a rig camera's IMU its
zero offset, which is set and saved."""

import unittest

from modules.camera import CameraSettings, ImuReadoutSettings, ImuSettings, StreamSettings
from modules.camera.oak_device import SensorSettings
from modules.camera.oak_device.device_settings import OakDeviceSettings
from modules.settings import Group
from modules.settings import Widget


class _SensorCamera(OakDeviceSettings):
    sensor: Group[SensorSettings] = Group(SensorSettings)


class TestParts(unittest.TestCase):
    def test_a_stream_starts_with_its_health(self) -> None:
        self.assertEqual(list(StreamSettings().fields), ['health', 'fps', 'latency'])

    def test_a_part_that_makes_a_stream_has_its_readings_first(self) -> None:
        self.assertEqual(list(SensorSettings().fields)[:4], ['health', 'fps', 'latency', 'auto_exposure'])

    def test_a_camera_starts_with_its_health(self) -> None:
        self.assertEqual(list(CameraSettings().fields)[:2], ['health', 'running'])

    def test_the_imu_is_a_rig_camera_s_last_group(self) -> None:
        self.assertEqual(list(ImuReadoutSettings().fields), ['health', 'tilt_measured', 'roll_measured'])
        self.assertEqual(list(ImuSettings().fields), ['health', 'tilt_measured', 'roll_measured', 'zero_tilt', 'zero_roll'])
        self.assertEqual(list(_SensorCamera().children), ['sensor', 'imu'])
        self.assertNotIn('imu', CameraSettings().children)

    def test_an_oak_reports_its_load_and_link(self) -> None:
        fields = list(OakDeviceSettings().fields)
        self.assertEqual(fields[-4:], ['cpu', 'memory', 'temperature', 'link_used'])
        self.assertIn('requested_fps', fields)

    def test_the_readings_stay_out_of_the_settings_file(self) -> None:
        saved = _SensorCamera().to_dict()
        for name in ('health', 'running', 'cpu', 'link_used'):
            self.assertNotIn(name, saved)
        self.assertEqual(saved['imu'], {'zero_tilt': 0.0, 'zero_roll': 0.0})
        self.assertNotIn('fps', saved['sensor'])


class TestZeroOffsetIsABox(unittest.TestCase):
    """Boxes, not sliders. `Widget.resolve` sends a bounded float to `slider`, so each is one
    stray `min=` away from silently becoming one — worth a test rather than a comment."""

    def test_it_resolves_to_number_boxes(self) -> None:
        for field in (ImuSettings.zero_tilt, ImuSettings.zero_roll):
            self.assertEqual(Widget.resolve(field), Widget.number)
            self.assertIsNone(field.min)
            self.assertIsNone(field.max)

    def test_it_is_recorded_in_the_settings_file(self) -> None:
        """It is a measurement, and it has to survive a save."""
        imu = ImuSettings()
        imu.zero_tilt, imu.zero_roll = 0.5, -2.2458989103710865
        self.assertEqual(imu.to_dict(), {'zero_tilt': 0.5, 'zero_roll': -2.2458989103710865})


if __name__ == '__main__':
    unittest.main()
