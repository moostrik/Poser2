"""A camera's settings: each part's group carries its own readings beside its settings, and the IMU its zero offset,
which is set and saved."""

import unittest

from modules.camera import CameraSettings, ImuReadoutSettings, ImuSettings, StreamSettings
from modules.camera.oak4 import Oak4SensorSettings
from modules.settings import Group
from modules.settings import Widget


class _SensorCamera(CameraSettings):
    """An app's camera class: the camera's status, then its parts' groups."""
    imu: Group[ImuSettings] = Group(ImuSettings)
    sensor: Group[Oak4SensorSettings] = Group(Oak4SensorSettings)


class TestParts(unittest.TestCase):
    def test_a_stream_starts_with_its_health(self) -> None:
        self.assertEqual(list(StreamSettings().fields), ['reason', 'health', 'fps', 'latency'])

    def test_a_part_that_makes_a_stream_has_its_readings_first(self) -> None:
        self.assertEqual(list(Oak4SensorSettings().fields)[:5], ['reason', 'health', 'fps', 'latency', 'resolution'])

    def test_a_camera_starts_with_its_health(self) -> None:
        self.assertEqual(list(CameraSettings().fields), ['reason', 'health', 'running', 'requested_fps'])

    def test_a_camera_has_no_groups_of_its_own(self) -> None:
        self.assertEqual(list(CameraSettings().children), [])

    def test_an_app_s_camera_class_keeps_its_groups_in_its_order(self) -> None:
        self.assertEqual(list(ImuReadoutSettings().fields), ['reason', 'health', 'tilt_measured', 'roll_measured'])
        self.assertEqual(list(ImuSettings().fields), ['reason', 'health', 'tilt_measured', 'roll_measured', 'zero_tilt', 'zero_roll'])
        self.assertEqual(list(_SensorCamera().children), ['imu', 'sensor'])

    def test_the_readings_stay_out_of_the_settings_file(self) -> None:
        saved = _SensorCamera().to_dict()
        for name in ('health', 'running'):
            self.assertNotIn(name, saved)
        self.assertEqual(saved['imu'], {'zero_tilt': 0.0, 'zero_roll': 0.0})
        self.assertNotIn('fps', saved['sensor'])
        self.assertNotIn('exposure_used', saved['sensor']['exposure'])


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
