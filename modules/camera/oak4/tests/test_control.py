"""What the OAK4's own live controls send, without a device: the depth config, the tracker's thresholds with the pose
crop's settings, the detector's thresholds and the highest ISO. Runs on a depthai 3 install."""

import struct
import unittest
from unittest.mock import MagicMock, patch

from modules.camera.oak4.control import DepthControl, DetectorControl, Oak4SensorControl, PoseCropControl, part_to_sensor
from modules.camera.oak4.pose_crop import SETTINGS_FORMAT
from modules.camera.oak4.sensor import FAR_LIMIT_M, NO_FAR_LIMIT_MM, DepthModel
from modules.camera.oak4.settings import DepthSettings, Oak4CameraSettings
from modules.settings import BaseSettings, Field, Group
from modules.tracker import PerCamTrackerSettings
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
    """The PC's settings the chain reads, as an app's hold them."""
    padding:    Field[float] = Field(0.25)
    interval:   Field[int]   = Field(1)
    confidence: Field[float] = Field(0.5)
    overlap:    Field[float] = Field(0.5)


class PoseCropControlTest(unittest.TestCase):
    def test_the_thresholds_and_the_crop_go_out_at_the_open_and_on_each_change_until_closed(self) -> None:
        tracker, crop = PerCamTrackerSettings(), PcSettings()
        queue = FakeQueue()
        control = PoseCropControl(tracker, crop, queue)        # pyright: ignore[reportArgumentType]
        tracker.add_center_threshold = 0.45
        tracker.lost_timeout = 1.5
        crop.padding = 0.5
        crop.interval = 2
        control.close()
        tracker.age_filter = 9
        crop.padding = 0.1
        sent = [struct.unpack(SETTINGS_FORMAT, bytes(message.getData())) for message in queue.sent]
        self.assertEqual([(each[0], each[1], *each[6:]) for each in sent],
                         [(3, 0.15, 2.0, 0.25, 1), (3, 0.45, 2.0, 0.25, 1), (3, 0.45, 1.5, 0.25, 1), (3, 0.45, 1.5, 0.5, 1),
                          (3, 0.45, 1.5, 0.5, 2)])


class DetectorControlTest(unittest.TestCase):
    def test_both_thresholds_go_out_at_the_open_and_on_each_change_until_closed(self) -> None:
        settings = PcSettings()
        queue = FakeQueue()
        control = DetectorControl(settings, queue)      # pyright: ignore[reportArgumentType]
        settings.confidence = 0.25
        settings.overlap = 0.75
        control.close()
        settings.confidence = 0.1
        self.assertEqual([(message.getConfidenceThreshold(), message.getIouThreshold()) for message in queue.sent],
                         [(0.5, 0.5), (0.25, 0.5), (0.25, 0.75)])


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


class ExposureRegionTest(unittest.TestCase):
    def test_a_frame_the_camera_straightens_has_its_region_where_the_sensor_took_it(self) -> None:
        """Placed off the part of the sensor the frame is cut from, not off the frame's transformation, which holds the
        warp; at no warp the two agree."""
        settings = Oak4CameraSettings()
        queue = FakeQueue()
        settings.sensor.exposure_region = Rect(0.25, 0.5, 0.5, 0.25)
        control = Oak4SensorControl(settings.sensor, settings.color_sensor, queue, cut_size=(992, 800))
        frame = MagicMock()
        frame.getTransformation.return_value.getSourceSize.return_value = (8000, 6000)
        with patch.object(Oak4SensorControl.__mro__[1], 'readback'):
            control.readback(frame)
        region = part_to_sensor((8000, 6000), (992, 800))
        self.assertEqual(region(0.0, 0.0) + region(1.0, 1.0), (280.0, 0.0, 7720.0, 6000.0))
        self.assertEqual(control._sensor_size, (8000, 6000))
        assert control._to_sensor is not None
        self.assertEqual(control._to_sensor(0.25, 0.5), (2140.0, 3000.0))
        frame.getTransformation.return_value.invTransformPoint.assert_not_called()
        control.close()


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
