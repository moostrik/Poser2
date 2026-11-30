"""The OAK4's own live controls: its color sensor's, both OAKs' with what only the OAK4 sets, the depth fields written
to Neural Depth, the tracker's thresholds and the pose crop's settings to the crop Script, and the detector's thresholds
to its parser."""

import logging
from typing import Any

import depthai as dai

from modules.settings import Field
from modules.tracker import PerCamTrackerSettings

from ..oak_device import ColorSensorControl, ColorSensorSettings, DetectorSettings, ToSensor

from .calibration import centered_part
from .pose_crop import CropSettings, pack_settings
from .sensor import FAR_LIMIT_M, NO_FAR_LIMIT_MM
from .settings import DepthSettings, Oak4SensorSettings

logger = logging.getLogger(__name__)


class Oak4SensorControl(ColorSensorControl):
    """The OAK4's color sensor bound to its open device: both OAKs' color sensor control, the highest ISO auto exposure
    may use, and the exposure region placed by the first frame's transformation. `cut_size`: the size of the frames as
    the sensor took them where the camera straightens them, whose region it then is; their transformation holds the
    warp."""

    def __init__(self, sensor: Oak4SensorSettings, color: ColorSensorSettings, control: dai.InputQueue,
                 cut_size: tuple[int, int] | None = None) -> None:
        self.oak4_sensor: Oak4SensorSettings = sensor       # set before the base class sends them all
        self._placed: bool = False
        self._cut_size: tuple[int, int] | None = cut_size
        super().__init__(sensor, color, control)
        self._bind(sensor, [(Oak4SensorSettings.auto_iso_limit, self._on_auto_iso_limit)])

    def readback(self, frame: dai.ImgFrame) -> None:
        """What the sensor chose, into the fields the auto modes hold; the first frame places the exposure region."""
        if not self._placed:
            self._placed = True
            transformation: dai.ImgTransformation = frame.getTransformation()
            sensor: tuple[int, int] = transformation.getSourceSize()
            self.place_exposure_region(frame_to_sensor(transformation) if self._cut_size is None
                                       else part_to_sensor(sensor, self._cut_size), sensor)
        super().readback(frame)

    def _apply(self) -> None:
        """The highest ISO first, as auto exposure works within it."""
        self._on_auto_iso_limit()
        super()._apply()

    def _on_auto_iso_limit(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureMaxISO(self.oak4_sensor.auto_iso_limit)
        self._send(ctrl)


def frame_to_sensor(transformation: dai.ImgTransformation) -> ToSensor:
    """A fraction of a delivered frame to the sensor's pixels, through the frame's transformation."""
    width, height = transformation.getSize()

    def to_sensor(x: float, y: float) -> tuple[float, float]:
        point = transformation.invTransformPoint(dai.Point2f(x * width, y * height, False))
        return point.x, point.y
    return to_sensor


def part_to_sensor(sensor: tuple[int, int], size: tuple[int, int]) -> ToSensor:
    """A fraction of a frame of `size` as the sensor took it to the pixels of the `sensor` it is cut from
    (`centered_part`)."""
    left, top, right, bottom = centered_part(sensor, size)
    return lambda x, y: (left + x * (right - left), top + y * (bottom - top))


class DepthControl:
    """Binds one camera's depth fields for as long as the device is open: every change sends all of
    them in one message, which is what Neural Depth takes. The callbacks run on the panel's thread."""

    def __init__(self, settings: DepthSettings, queue: dai.InputQueue) -> None:
        self.settings: DepthSettings = settings
        self.queue: dai.InputQueue = queue
        self._fields: list[Field[Any]] = [DepthSettings.confidence, DepthSettings.edge, DepthSettings.temporal_filter, DepthSettings.temporal_alpha,
                              DepthSettings.temporal_delta, DepthSettings.near, DepthSettings.far]
        for field in self._fields:
            self.settings.bind(field, self._send)
        self._send()

    def close(self) -> None:
        for field in self._fields:
            self.settings.unbind(field, self._send)
        self._fields = []

    def build_message(self) -> dai.NeuralDepthConfig:
        s: DepthSettings = self.settings
        message = dai.NeuralDepthConfig()
        message.setConfidenceThreshold(s.confidence)
        message.setEdgeThreshold(s.edge)
        message.postProcessing.temporalFilter.enable = s.temporal_filter
        message.postProcessing.temporalFilter.alpha = s.temporal_alpha
        message.postProcessing.temporalFilter.delta = s.temporal_delta
        message.postProcessing.thresholdFilter.minRange = round(s.near * 1000.0)
        message.postProcessing.thresholdFilter.maxRange = NO_FAR_LIMIT_MM if s.far >= FAR_LIMIT_M else round(s.far * 1000.0)
        return message

    def _send(self, value=None) -> None:
        try:
            self.queue.send(self.build_message())
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'depth settings not sent: {exc}')


class PoseCropControl:
    """Binds the tracker's thresholds and the pose crop's settings for as long as the device is open: every change sends
    all of them in one message to the crop Script, which picks the players and cuts their crops by them. The callbacks
    run on the panel's thread."""

    def __init__(self, tracker: PerCamTrackerSettings, crop: CropSettings, queue: dai.InputQueue) -> None:
        self.tracker: PerCamTrackerSettings = tracker
        self.crop: CropSettings = crop
        self.queue: dai.InputQueue = queue
        self._fields: list[tuple[PerCamTrackerSettings | CropSettings, Field[Any]]] = [
            *((tracker, field) for field in tracker.fields.values()),
            *((crop, crop.fields[name]) for name in ('padding', 'interval'))]
        for settings, field in self._fields:
            settings.bind(field, self._send)
        self._send()

    def close(self) -> None:
        for settings, field in self._fields:
            settings.unbind(field, self._send)
        self._fields = []

    def _send(self, value=None) -> None:
        message = dai.Buffer()
        message.setData(pack_settings(self.tracker, self.crop))
        try:
            self.queue.send(message)
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'pose crop settings not sent: {exc}')


class DetectorControl:
    """Binds the detector's thresholds for as long as the device is open: every change sends both in one message, which
    is what the detection parser takes. The callbacks run on the panel's thread."""

    def __init__(self, settings: DetectorSettings, queue: dai.InputQueue) -> None:
        self.settings: DetectorSettings = settings
        self.queue: dai.InputQueue = queue
        self._fields: list[Field[Any]] = [settings.fields[name] for name in ('confidence', 'overlap')]
        for field in self._fields:
            self.settings.bind(field, self._send)
        self._send()

    def close(self) -> None:
        for field in self._fields:
            self.settings.unbind(field, self._send)
        self._fields = []

    def _send(self, value=None) -> None:
        message = dai.DetectionParserConfig()
        message.setConfidenceThreshold(self.settings.confidence)
        message.setIouThreshold(self.settings.overlap)
        try:
            self.queue.send(message)
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'detector thresholds not sent: {exc}')
