"""The OAK4's color sensor's live control: both OAKs' color sensor control with what only the OAK4 sets. The stages'
controls sit with their stages (`stages/`)."""

import depthai as dai

from ..oak_device import ColorSensorControl, ToSensor

from .settings import Oak4SensorSettings


class Oak4SensorControl(ColorSensorControl):
    """The OAK4's color sensor bound to its open device: both OAKs' color sensor control, the highest ISO auto exposure
    may use, and the exposure region placed by the first frame's transformation."""

    def __init__(self, sensor: Oak4SensorSettings, control: dai.InputQueue) -> None:
        self.oak4_sensor: Oak4SensorSettings = sensor       # set before the base class sends them all
        self._placed: bool = False
        super().__init__(sensor, control)
        self._bind(sensor, [(Oak4SensorSettings.auto_iso_limit, self._on_auto_iso_limit)])

    def readback(self, frame: dai.ImgFrame) -> None:
        """What the sensor chose, into the fields the auto modes hold; the first frame places the exposure region."""
        if not self._placed:
            self._placed = True
            transformation: dai.ImgTransformation = frame.getTransformation()
            self.place_exposure_region(frame_to_sensor(transformation), transformation.getSourceSize())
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
