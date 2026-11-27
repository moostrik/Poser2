"""What the OAK4's own live controls send, without a device: the depth config and the highest ISO. Runs on a
depthai 3 install."""

import unittest

from modules.camera.oak4.control import DepthControl, Oak4SensorControl
from modules.camera.oak4.sensor import FAR_LIMIT_M, NO_FAR_LIMIT_MM, DepthModel
from modules.camera.oak4.settings import DepthSettings, Oak4CameraSettings
from modules.settings import Group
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


class Oak4SensorControlTest(unittest.TestCase):
    def test_the_highest_iso_goes_out_first_and_on_a_change(self) -> None:
        settings = Oak4CameraSettings()
        queue = FakeQueue()
        control = Oak4SensorControl(settings.sensor, settings.color_sensor, queue)
        opened: int = len(queue.sent)
        settings.sensor.auto_iso_limit = 800
        self.assertEqual(len(queue.sent), opened + 1)
        control.close()
        settings.sensor.auto_iso_limit = 400
        self.assertEqual(len(queue.sent), opened + 1)


class DepthCameraSettings(Oak4CameraSettings):
    """An app's OAK4 with depth, as an app's camera class adds the group."""
    depth: Group[DepthSettings] = Group(DepthSettings)


class SettingsTest(unittest.TestCase):
    def test_the_region_and_the_depth_group_survive_a_settings_file(self) -> None:
        settings = DepthCameraSettings()
        settings.sensor.exposure_region = Rect(0.1, 0.2, 0.3, 0.4)
        settings.depth.depth_model = DepthModel.NEURAL_384
        settings.depth.far = 5.0
        saved = settings.to_dict()
        loaded = DepthCameraSettings()
        loaded.update_from_dict(saved)
        self.assertEqual(loaded.sensor.exposure_region, Rect(0.1, 0.2, 0.3, 0.4))
        self.assertEqual((loaded.depth.depth_model, loaded.depth.far), (DepthModel.NEURAL_384, 5.0))

    def test_an_oak4_without_depth_has_no_depth_setting(self) -> None:
        self.assertNotIn('depth', Oak4CameraSettings().to_dict())


if __name__ == '__main__':
    unittest.main()
