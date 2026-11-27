"""Every resolution label a sensor has maps to its depthai sensor mode."""

import unittest

from modules.camera import CameraResolution
from modules.camera.geometry.sensor_modes import MONO_RESOLUTIONS
from modules.camera.oakd.sensor import mono_mode, color_mode


class SensorModeTest(unittest.TestCase):
    def test_shared_labels_map_to_both_sensors(self) -> None:
        for label in (CameraResolution.P720, CameraResolution.P800):
            self.assertIsNotNone(mono_mode(label))
            self.assertIsNotNone(color_mode(label))

    def test_every_mono_label_has_its_mode(self) -> None:
        for label in MONO_RESOLUTIONS:
            self.assertIsNotNone(mono_mode(label))

    def test_every_color_label_has_its_mode(self) -> None:
        for label in CameraResolution:
            self.assertIsNotNone(color_mode(label))


if __name__ == '__main__':
    unittest.main()
