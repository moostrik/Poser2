"""A camera's settings: the fields each class of readings has, and an OAK's IMU alignment, which is set and saved."""

import unittest

from modules.camera import CameraReadings, CameraSettings, DepthReadings, RigCameraReadings, RigCameraSettings
from modules.camera.oak_device.device_settings import ImuAlignmentSettings, OakDeviceSettings, OakReadings
from modules.settings import Widget

RATES: list[str] = ['running', 'video_fps']
RIG: list[str] = ['video_latency', 'tracker_fps', 'tracker_latency', 'tracklets', 'poses_fps',
                  'tilt_measured', 'roll_measured']
DEPTH: list[str] = ['depth_fps', 'depth_latency']
OAK: list[str] = ['cpu', 'memory', 'temperature', 'link', 'fov_factory']


class TestReadings(unittest.TestCase):
    def test_each_class_has_what_its_backend_writes(self) -> None:
        for readings, names in ((CameraReadings, RATES), (RigCameraReadings, RATES + RIG), (DepthReadings, DEPTH),
                                (OakReadings, RATES + RIG + OAK)):
            with self.subTest(readings=readings.__name__):
                self.assertEqual(list(readings().fields), names)

    def test_each_camera_has_its_readings(self) -> None:
        for settings, readings in ((CameraSettings, CameraReadings), (RigCameraSettings, RigCameraReadings),
                                   (OakDeviceSettings, OakReadings)):
            self.assertIs(type(settings().readings), readings)

    def test_a_camera_with_depth_has_both(self) -> None:
        class Readings(DepthReadings, OakReadings):
            pass
        self.assertEqual(list(Readings().fields), RATES + RIG + OAK + DEPTH)    # the depth after the video, as the chain runs


class TestImuAlignmentIsABox(unittest.TestCase):
    """Boxes, not sliders. `Widget.resolve` sends a bounded float to `slider`, so each is one
    stray `min=` away from silently becoming one — worth a test rather than a comment."""

    def test_it_resolves_to_number_boxes(self) -> None:
        for field in (ImuAlignmentSettings.tilt, ImuAlignmentSettings.roll):
            self.assertEqual(Widget.resolve(field), Widget.number)
            self.assertIsNone(field.min)
            self.assertIsNone(field.max)

    def test_it_is_recorded_in_the_settings_file(self) -> None:
        """It is a measurement, and it has to survive a save."""
        alignment = ImuAlignmentSettings()
        alignment.tilt, alignment.roll = 0.5, -2.2458989103710865
        self.assertEqual(alignment.to_dict(), {'tilt': 0.5, 'roll': -2.2458989103710865})

    def test_the_readings_stay_out_of_the_settings_file(self) -> None:
        self.assertEqual(OakDeviceSettings().to_dict()['readings'], {})


if __name__ == '__main__':
    unittest.main()
