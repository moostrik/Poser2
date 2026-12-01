"""A camera's settings: the fields each class of readings has, and a rig camera's `roll_offset`, which is set and saved."""

import unittest

from modules.camera import CameraReadings, CameraSettings, DepthReadings, RigCameraReadings, RigCameraSettings
from modules.camera.oak_device.device_settings import OakDeviceSettings, OakReadings
from modules.settings import Widget

RATES: list[str] = ['video_fps', 'video_low_fps']
RIG: list[str] = ['video_latency', 'video_latency_p99', 'tracker_fps', 'tracker_latency', 'tracklets',
                  'tilt_measured', 'roll_measured', 'tilt_corrected', 'roll_corrected']
DEPTH: list[str] = ['depth_fps', 'depth_latency', 'depth_latency_p99']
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


class TestRollOffsetIsABox(unittest.TestCase):
    """A box, not a slider. `Widget.resolve` sends a bounded float to `slider`, so this is one
    stray `min=` away from silently becoming one — worth a test rather than a comment."""

    def test_it_resolves_to_a_number_box(self) -> None:
        field = RigCameraSettings.roll_offset
        self.assertEqual(Widget.resolve(field), Widget.number)
        self.assertIsNone(field.min)
        self.assertIsNone(field.max)

    def test_it_is_recorded_in_the_settings_file(self) -> None:
        """It is a measurement, and it has to survive a save."""
        camera = RigCameraSettings()
        camera.roll_offset = -2.2458989103710865
        self.assertEqual(camera.to_dict()['roll_offset'], -2.2458989103710865)

    def test_the_readings_stay_out_of_the_settings_file(self) -> None:
        self.assertEqual(OakDeviceSettings().to_dict()['readings'], {})


if __name__ == '__main__':
    unittest.main()
