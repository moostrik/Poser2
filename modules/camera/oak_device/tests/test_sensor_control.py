"""The sensors' controls shared by both OAKs: the color's every value goes out once at the open, a change sends its own,
the balance in use comes back off a frame; the exposure region in the sensor's pixels; the IR lights go off at the
close, a device names its IR lights. Runs without a device, on depthai 2 or 3."""

import unittest
from unittest.mock import MagicMock

import depthai as dai

from modules.camera.oak_device import ANTI_BANDING_MODES, AntiBanding, ColorControl, ColorSettings, IrLightControl, \
    IrLightSettings, has_ir_lights, sensor_region
from modules.utils import Rect

COLOR_VALUES: int = 8       # auto balance, its lock, brightness, contrast, saturation, luma and chroma denoise, sharpness


class FakeQueue:
    def __init__(self) -> None:
        self.sent: list[dai.CameraControl] = []

    def send(self, msg: dai.CameraControl) -> None:
        self.sent.append(msg)


def a_frame() -> MagicMock:
    frame = MagicMock()
    frame.getColorTemperature.return_value = 5600
    return frame


class ColorControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sensor = ColorSettings()
        self.queue = FakeQueue()
        self.control = ColorControl(self.sensor, self.queue)

    def tearDown(self) -> None:
        self.control.close()

    def test_every_value_goes_out_once_at_the_open(self) -> None:
        self.assertEqual(len(self.queue.sent), COLOR_VALUES)

    def test_a_color_change_sends_its_value(self) -> None:
        self.sensor.sharpness = 2
        self.sensor.chroma_denoise = 1
        self.assertEqual(len(self.queue.sent), COLOR_VALUES + 2)

    def test_after_closing_a_color_change_sends_nothing(self) -> None:
        self.control.close()
        self.sensor.contrast = 3
        self.assertEqual(len(self.queue.sent), COLOR_VALUES)

    def test_the_balance_in_use_comes_back_off_a_frame_and_leaves_the_settings(self) -> None:
        saved = self.sensor.to_dict()
        self.control.readback(a_frame())
        self.assertEqual(self.sensor.balance_used, 5600)
        self.assertEqual(self.sensor.to_dict(), saved)          # a settings file sees no change

    def test_auto_balance_switched_off_takes_over_the_balance_in_use(self) -> None:
        self.control.readback(a_frame())
        self.sensor.auto_balance = False
        self.assertEqual(self.sensor.balance, 5600)


class IrLightControlTest(unittest.TestCase):
    def test_the_lights_are_set_at_the_open_and_off_at_the_close(self) -> None:
        lights = IrLightSettings(flood_light=0.5)
        device = MagicMock()
        control = IrLightControl(lights, device)
        device.setIrFloodLightIntensity.assert_called_with(0.5)
        lights.dot_projector = 0.25
        device.setIrLaserDotProjectorIntensity.assert_called_with(0.25)
        control.close()
        device.setIrFloodLightIntensity.assert_called_with(0.0)
        device.setIrLaserDotProjectorIntensity.assert_called_with(0.0)


SENSOR: tuple[int, int] = (4000, 3000)


class IrLightsTest(unittest.TestCase):
    def test_a_device_names_its_ir_lights(self) -> None:
        device = MagicMock()
        device.getIrDrivers.return_value = []
        self.assertFalse(has_ir_lights(device))
        device.getIrDrivers.return_value = [('LM3644', 2, 0x63)]
        self.assertTrue(has_ir_lights(device))


class SensorRegionTest(unittest.TestCase):
    @staticmethod
    def to_sensor(x: float, y: float) -> tuple[float, float]:
        """A frame that is the sensor's middle: 4000x3000 with 1000 cut off each side, none off the top."""
        return 1000.0 + x * 2000.0, y * 3000.0

    def test_the_whole_frame_is_the_cropped_part_of_the_sensor(self) -> None:
        self.assertEqual(sensor_region(Rect(0.0, 0.0, 1.0, 1.0), self.to_sensor, SENSOR), (1000, 0, 2000, 3000))

    def test_a_region_of_the_delivered_frame_maps_straight_to_the_sensors_pixels(self) -> None:
        self.assertEqual(sensor_region(Rect(0.25, 0.5, 0.5, 0.25), self.to_sensor, SENSOR), (1500, 1500, 1000, 750))

    def test_a_mirrored_frame_gives_the_same_box(self) -> None:
        def mirrored(x: float, y: float) -> tuple[float, float]:
            return self.to_sensor(1.0 - x, y)
        self.assertEqual(sensor_region(Rect(0.0, 0.0, 0.25, 1.0), mirrored, SENSOR), (2500, 0, 500, 3000))

    def test_a_region_past_the_sensor_stays_inside_it(self) -> None:
        def wider(x: float, y: float) -> tuple[float, float]:
            return -500.0 + x * 5000.0, -100.0 + y * 3200.0
        self.assertEqual(sensor_region(Rect(0.0, 0.0, 1.0, 1.0), wider, SENSOR), (0, 0, 4000, 3000))

    def test_every_anti_banding_mode_has_its_depthai_mode(self) -> None:
        self.assertEqual(set(ANTI_BANDING_MODES), set(AntiBanding))

    def test_the_mains_is_chosen_never_detected(self) -> None:
        self.assertEqual([mode.name for mode in AntiBanding], ['OFF', 'MAINS_50_HZ', 'MAINS_60_HZ'])


if __name__ == '__main__':
    unittest.main()
