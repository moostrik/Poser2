"""The OAK-D's sensor groups: the mono and the color sensor each its own class, both with the OAK-D's exposure and its
ranges, the color one with its color. Runs without a device, on a depthai 2 install."""

import unittest

from modules.camera import StreamSettings
from modules.camera.oakd import ColorSettings, OakColorSensorSettings, OakExposureSettings, OakSensorSettings
from modules.camera.oakd.sensor import EXPOSURE_RANGE, ISO_RANGE


class SensorGroupTest(unittest.TestCase):
    def test_the_exposure_takes_the_ranges_of_the_oak_d(self) -> None:
        self.assertEqual((OakExposureSettings.exposure.min, OakExposureSettings.exposure.max), EXPOSURE_RANGE)
        self.assertEqual((OakExposureSettings.iso.min, OakExposureSettings.iso.max), ISO_RANGE)

    def test_the_exposure_is_in_the_order_it_is_sent(self) -> None:
        self.assertEqual(list(OakExposureSettings().fields),
                         ['anti_banding', 'exposure_compensation', 'auto_exposure', 'auto_exposure_lock', 'exposure',
                          'exposure_used', 'iso', 'iso_used', 'exposure_region'])

    def test_both_sensors_have_the_exposure_and_only_the_color_one_its_color(self) -> None:
        mono, color = OakSensorSettings(), OakColorSensorSettings()
        self.assertIsInstance(mono.exposure, OakExposureSettings)
        self.assertIsInstance(color.exposure, OakExposureSettings)
        self.assertIsInstance(color.color, ColorSettings)
        self.assertEqual(list(mono.children), ['exposure'])
        self.assertEqual(list(color.children), ['exposure', 'color'])

    def test_each_sensor_is_a_stream_and_neither_extends_the_other(self) -> None:
        for sensor in (OakSensorSettings, OakColorSensorSettings):
            self.assertTrue(issubclass(sensor, StreamSettings))
        self.assertFalse(issubclass(OakColorSensorSettings, OakSensorSettings))
        self.assertFalse(issubclass(OakSensorSettings, OakColorSensorSettings))


if __name__ == '__main__':
    unittest.main()
