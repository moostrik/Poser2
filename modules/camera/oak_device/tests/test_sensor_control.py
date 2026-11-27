"""The sensors' settings and controls, shared by both OAKs: every value goes out once at the open, a change sends its
own, the auto values come back off a frame, the exposure region goes out once placed, the IR lights go off at the
close, only what a person set counts. Runs without a device, on depthai 2 or 3."""

import unittest
from datetime import timedelta
from unittest.mock import MagicMock

import depthai as dai

from modules.camera.oak_device import ANTI_BANDING_MODES, AntiBanding, ColorSensorControl, ColorSensorSettings, \
    IrLightControl, IrLightSettings, SensorControl, SensorSettings, has_ir_lights, require_defaults, sensor_region, \
    set_fields
from modules.utils import Rect

SENSOR_VALUES: int = 4      # anti-banding, compensation, auto exposure, its lock
COLOR_VALUES: int = 8       # auto balance, its lock, brightness, contrast, saturation, luma and chroma denoise, sharpness


class FakeQueue:
    def __init__(self) -> None:
        self.sent: list[dai.CameraControl] = []

    def send(self, msg: dai.CameraControl) -> None:
        self.sent.append(msg)


def a_frame() -> MagicMock:
    frame = MagicMock()
    frame.getExposureTime.return_value = timedelta(microseconds=8333)
    frame.getSensitivity.return_value = 400
    frame.getColorTemperature.return_value = 5600
    return frame


class SensorControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sensor = SensorSettings()
        self.queue = FakeQueue()
        self.control = SensorControl(self.sensor, self.queue)

    def tearDown(self) -> None:
        self.control.close()

    def test_every_value_goes_out_once_at_the_open(self) -> None:
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES)

    def test_a_change_sends_its_value(self) -> None:
        self.sensor.auto_exposure = False                   # manual: the exposure goes out
        self.sensor.exposure = 2000
        self.sensor.exposure_compensation = 2
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES + 3)

    def test_the_exposure_region_goes_out_once_placed(self) -> None:
        self.sensor.exposure_region = Rect(0.0, 0.0, 0.5, 0.5)
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES)
        self.control.place_exposure_region(lambda x, y: (x * 1000.0, y * 800.0), (1000, 800))
        self.sensor.exposure_region = Rect(0.0, 0.0, 1.0, 1.0)
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES + 2)

    def test_after_closing_a_change_sends_nothing(self) -> None:
        self.control.close()
        self.sensor.exposure_compensation = 3
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES)

    def test_the_auto_values_come_back_off_a_frame(self) -> None:
        self.control.readback(a_frame())
        self.assertEqual((self.sensor.exposure, self.sensor.iso), (8333, 400))

    def test_a_manual_value_is_not_read_back(self) -> None:
        self.sensor.auto_exposure = False
        self.control.readback(a_frame())
        self.assertEqual((self.sensor.exposure, self.sensor.iso), (1000, 100))


class ColorSensorControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.sensor = SensorSettings()
        self.color = ColorSensorSettings()
        self.queue = FakeQueue()
        self.control = ColorSensorControl(self.sensor, self.color, self.queue)

    def tearDown(self) -> None:
        self.control.close()

    def test_every_value_goes_out_once_at_the_open(self) -> None:
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES + COLOR_VALUES)

    def test_a_color_change_sends_its_value(self) -> None:
        self.color.sharpness = 2
        self.color.chroma_denoise = 1
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES + COLOR_VALUES + 2)

    def test_after_closing_a_color_change_sends_nothing(self) -> None:
        self.control.close()
        self.color.contrast = 3
        self.assertEqual(len(self.queue.sent), SENSOR_VALUES + COLOR_VALUES)

    def test_the_balance_comes_back_off_a_frame(self) -> None:
        self.control.readback(a_frame())
        self.assertEqual((self.sensor.exposure, self.color.balance), (8333, 5600))

    def test_a_manual_balance_is_not_read_back(self) -> None:
        self.color.auto_balance = False
        self.control.readback(a_frame())
        self.assertEqual(self.color.balance, 1000)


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


class SetFieldsTest(unittest.TestCase):
    def test_only_what_a_person_set_counts(self) -> None:
        color = ColorSensorSettings()
        self.assertEqual(set_fields(color), [])
        color.balance = 5500                                # READWRITE: a read-back
        self.assertEqual(set_fields(color), [])
        color.sharpness = 2
        color.auto_balance = False
        self.assertEqual(set_fields(color), ['auto_balance', 'sharpness'])

    def test_a_set_group_refuses_naming_its_fields(self) -> None:
        lights = IrLightSettings(flood_light=0.5)
        with self.assertRaisesRegex(ValueError, 'cam: ir_lights flood_light set on a device without IR lights'):
            require_defaults(lights, 'ir_lights', 'on a device without IR lights', 'cam')
        require_defaults(IrLightSettings(), 'ir_lights', 'on a device without IR lights', 'cam')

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


if __name__ == '__main__':
    unittest.main()
