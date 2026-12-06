"""What the OAK4's own live controls send, without a device: the depth config, the pose crop's
settings, the detector's thresholds and the exposure. Runs on a depthai 3 install."""

import struct
import unittest
from datetime import timedelta
from unittest.mock import MagicMock

from modules.camera import CameraSettings
from modules.camera.oak4.exposure_control import Oak4ExposureControl
from modules.camera.oak4.stages.depth import DepthControl
from modules.camera.oak4.stages.detector import DetectorControl
from modules.camera.oak4.stages.nms import SETTINGS_FORMAT as NMS_FORMAT
from modules.camera.oak4.stages.pose_crop import SETTINGS_FORMAT, CameraPoseCropSettings, PoseCropControl
from modules.camera.oak4.sensor import FAR_LIMIT_M, NO_FAR_LIMIT_MM
from modules.camera.oak_device import AntiBanding
from modules.camera.oak4.settings import DepthSettings, Oak4ExposureSettings, Oak4SensorSettings
from modules.settings import BaseSettings, Field, Group
from modules.utils import Rect


class FakeQueue:
    def __init__(self) -> None:
        self.sent: list = []

    def send(self, message) -> None:
        self.sent.append(message)


class DepthControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = DepthSettings()
        self.queue = FakeQueue()
        self.control = DepthControl(self.settings, self.queue)

    def tearDown(self) -> None:
        self.control.close()

    def test_the_values_go_out_once_at_the_open(self) -> None:
        self.assertEqual(len(self.queue.sent), 1)
        self.assertEqual(self.queue.sent[0].getConfidenceThreshold(), 125)
        self.assertEqual(self.queue.sent[0].getEdgeThreshold(), 10)
        self.assertFalse(self.queue.sent[0].postProcessing.temporalFilter.enable)

    def test_a_change_sends_every_value(self) -> None:
        self.settings.confidence = 200
        self.settings.temporal_filter = True
        self.settings.temporal_alpha = 0.25
        self.assertEqual(len(self.queue.sent), 4)
        message = self.queue.sent[-1]
        self.assertEqual(message.getConfidenceThreshold(), 200)
        self.assertTrue(message.postProcessing.temporalFilter.enable)
        self.assertAlmostEqual(message.postProcessing.temporalFilter.alpha, 0.25)

    def test_near_and_far_go_out_in_millimetres(self) -> None:
        self.settings.near = 0.5
        self.settings.far = 4.0
        limits = self.queue.sent[-1].postProcessing.thresholdFilter
        self.assertEqual((limits.minRange, limits.maxRange), (500, 4000))

    def test_far_at_the_top_is_no_limit(self) -> None:
        self.settings.far = 4.0
        self.settings.far = FAR_LIMIT_M
        self.assertEqual(self.queue.sent[-1].postProcessing.thresholdFilter.maxRange, NO_FAR_LIMIT_MM)

    def test_after_closing_a_change_sends_nothing(self) -> None:
        self.control.close()
        self.settings.confidence = 90
        self.assertEqual(len(self.queue.sent), 1)


class PcSettings(BaseSettings):
    """The PC's settings the camera pipeline reads, as an app's hold them."""
    padding:    Field[float] = Field(0.25)
    confidence: Field[float] = Field(0.5)
    overlap:    Field[float] = Field(0.5)


class PoseCropControlTest(unittest.TestCase):
    def test_the_thresholds_and_the_crop_go_out_at_the_open_and_on_each_change_until_closed(self) -> None:
        settings = CameraPoseCropSettings()
        queue = FakeQueue()
        control = PoseCropControl(settings, queue)        # pyright: ignore[reportArgumentType]
        settings.enter.center = 0.45
        settings.stay.timeout = 1.5
        settings.padding = 0.5
        control.close()
        settings.enter.delay = 0.2
        settings.padding = 0.1
        sent = [struct.unpack(SETTINGS_FORMAT, bytes(message.getData())) for message in queue.sent]
        self.assertEqual([(each[0], each[1], *each[6:]) for each in sent],
                         [(0.06, 0.15, 2.0, 0.25), (0.06, 0.45, 2.0, 0.25), (0.06, 0.45, 1.5, 0.25), (0.06, 0.45, 1.5, 0.5)])


class DetectorControlTest(unittest.TestCase):
    def test_both_thresholds_go_out_at_the_open_and_on_each_change_until_closed(self) -> None:
        settings = PcSettings()
        queue = FakeQueue()
        nms = FakeQueue()
        control = DetectorControl(settings, queue, nms)     # pyright: ignore[reportArgumentType]
        settings.confidence = 0.25
        settings.overlap = 0.75
        control.close()
        settings.confidence = 0.1
        self.assertEqual([(message.getConfidenceThreshold(), message.getIouThreshold()) for message in queue.sent],
                         [(0.5, 0.5), (0.25, 0.5), (0.25, 0.75)])
        self.assertEqual([struct.unpack(NMS_FORMAT, bytes(message.getData()))[0] for message in nms.sent], [0.5, 0.5, 0.75])


EXPOSURE_VALUES: int = 5    # the highest ISO, anti-banding, compensation, auto exposure, its lock


def a_frame() -> MagicMock:
    """A frame whose transformation is the sensor's middle: 8000x6000, the frame 992x800 at 7.5 sensor pixels each,
    280 cut off the left."""
    frame = MagicMock()
    frame.getExposureTime.return_value = timedelta(microseconds=8333)
    frame.getSensitivity.return_value = 400
    transformation = frame.getTransformation.return_value
    transformation.getSourceSize.return_value = (8000, 6000)
    transformation.getSize.return_value = (992, 800)
    transformation.invTransformPoint.side_effect = lambda point: MagicMock(x=280.0 + point.x * 7.5, y=point.y * 7.5)
    return frame


class Oak4ExposureControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.exposure = Oak4ExposureSettings()
        self.queue = FakeQueue()
        self.control = Oak4ExposureControl(self.exposure, self.queue)

    def tearDown(self) -> None:
        self.control.close()

    def test_every_value_goes_out_once_at_the_open(self) -> None:
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES)

    def test_a_change_sends_its_value(self) -> None:
        self.exposure.auto_exposure = False                 # manual: the exposure goes out
        self.exposure.exposure = 2000
        self.exposure.exposure_compensation = 2
        self.exposure.auto_iso_limit = 800
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES + 4)

    def test_after_closing_a_change_sends_nothing(self) -> None:
        self.control.close()
        self.exposure.exposure_compensation = 3
        self.exposure.auto_iso_limit = 400
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES)

    def test_the_region_goes_out_where_the_first_frame_s_transformation_takes_it(self) -> None:
        self.exposure.exposure_region = Rect(0.25, 0.5, 0.5, 0.25)
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES)
        self.control.readback(a_frame())
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES + 1)
        self.assertEqual(self.control._sensor_size, (8000, 6000))
        assert self.control._to_sensor is not None
        self.assertEqual(self.control._to_sensor(0.25, 0.5), (2140.0, 3000.0))
        self.control.readback(a_frame())
        self.assertEqual(len(self.queue.sent), EXPOSURE_VALUES + 1)     # placed once

    def test_the_values_in_use_come_back_off_a_frame_and_leave_the_settings(self) -> None:
        saved = self.exposure.to_dict()
        self.control.readback(a_frame())
        self.assertEqual((self.exposure.exposure_used, self.exposure.iso_used), (8333, 400))
        self.assertEqual(self.exposure.to_dict(), saved)        # a settings file sees no change

    def test_auto_switched_off_takes_over_the_values_in_use(self) -> None:
        self.control.readback(a_frame())
        self.exposure.auto_exposure = False
        self.assertEqual((self.exposure.exposure, self.exposure.iso), (8333, 400))

    def test_auto_switched_off_before_a_frame_keeps_the_settings(self) -> None:
        before = (self.exposure.exposure, self.exposure.iso)
        self.exposure.auto_exposure = False
        self.assertEqual((self.exposure.exposure, self.exposure.iso), before)

    def test_a_file_with_auto_anti_banding_gets_50_hz(self) -> None:
        with self.assertLogs('modules.settings', 'WARNING'):
            self.exposure.update_from_dict({'anti_banding': 'AUTO'})
        self.assertEqual(self.exposure.anti_banding, AntiBanding.MAINS_50_HZ)


class DepthCameraSettings(CameraSettings):
    """An app's OAK4 with its sensor and depth, as an app's camera class adds the groups."""
    sensor: Group[Oak4SensorSettings] = Group(Oak4SensorSettings)
    depth: Group[DepthSettings] = Group(DepthSettings)


class SettingsTest(unittest.TestCase):
    def test_the_region_and_the_depth_group_survive_a_settings_file(self) -> None:
        settings = DepthCameraSettings()
        settings.sensor.exposure.exposure_region = Rect(0.1, 0.2, 0.3, 0.4)
        settings.depth.far = 5.0
        saved = settings.to_dict()
        loaded = DepthCameraSettings()
        loaded.update_from_dict(saved)
        self.assertEqual(loaded.sensor.exposure.exposure_region, Rect(0.1, 0.2, 0.3, 0.4))
        self.assertEqual(loaded.depth.far, 5.0)

    def test_an_oak4_without_depth_has_no_depth_setting(self) -> None:
        self.assertNotIn('depth', CameraSettings().to_dict())


if __name__ == '__main__':
    unittest.main()
