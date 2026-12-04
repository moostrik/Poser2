"""The OAK-D's one sensor group: its kind says which sensor gives the video, and a color one keeps the OAK-D's exposure
and ISO ranges. Runs without a device, on a depthai 2 install."""

import unittest

from modules.camera.oak_device import ColorSensorSettings, SensorSettings
from modules.camera.oakd import OakCameraSettings, OakColorSensorSettings, OakSensorSettings
from modules.camera.oakd.sensor import EXPOSURE_RANGE, ISO_RANGE


class SensorGroupTest(unittest.TestCase):
    def test_the_color_sensor_takes_the_ranges_of_the_oak_d(self) -> None:
        self.assertIs(OakColorSensorSettings.exposure, OakSensorSettings.exposure)
        self.assertIs(OakColorSensorSettings.iso, OakSensorSettings.iso)
        self.assertEqual((OakColorSensorSettings.exposure.min, OakColorSensorSettings.exposure.max), EXPOSURE_RANGE)
        self.assertEqual((OakColorSensorSettings.iso.min, OakColorSensorSettings.iso.max), ISO_RANGE)

    def test_the_color_sensor_has_every_sensor_s_settings_then_the_color_ones(self) -> None:
        fields = list(OakColorSensorSettings().fields)
        self.assertEqual(fields[:len(SensorSettings().fields)], list(SensorSettings().fields))
        self.assertEqual(fields[len(SensorSettings().fields):], [name for name in ColorSensorSettings().fields
                                                                 if name not in SensorSettings().fields])

    def test_a_camera_s_sensor_is_mono_unless_its_class_says_color(self) -> None:
        self.assertNotIsInstance(OakCameraSettings().sensor, ColorSensorSettings)
        self.assertIsInstance(OakColorSensorSettings(), ColorSensorSettings)


if __name__ == '__main__':
    unittest.main()
