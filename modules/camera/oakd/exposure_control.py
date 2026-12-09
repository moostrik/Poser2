"""OakExposureControl: the OAK-D's exposure settings bound to its open device. The color is both OAKs'
(`oak_device.ColorControl`)."""

import logging
from collections.abc import Callable
from typing import Any

import depthai as dai

from modules.settings import Field

from .. import SensorReading
from ..oak_device import ANTI_BANDING_MODES, ControlQueue, ToSensor, sensor_reading, sensor_region

from .settings import OakExposureSettings

logger = logging.getLogger(__name__)


class OakExposureControl:
    """The OAK-D's exposure bound to its open device's control queue: every value sent once on construction, in the
    order of its settings, the exposure region through `to_sensor`, where the delivered frame lies on the sensor of
    `sensor_size`; the values in use read back off each frame into the `_used` fields; auto exposure switched off
    takes over the values in use as the manual ones. `close()` unbinds."""

    def __init__(self, exposure: OakExposureSettings, control: ControlQueue, to_sensor: ToSensor,
                 sensor_size: tuple[int, int]) -> None:
        self.exposure: OakExposureSettings = exposure
        self.control: ControlQueue = control
        self._to_sensor: ToSensor = to_sensor
        self._sensor_size: tuple[int, int] = sensor_size
        self._in_use: tuple[int, int] | None = None    # (exposure, iso) the last frame told; set whole, so a takeover needs no lock
        self._bindings: list[tuple[Field[Any], Callable[..., None]]] = [
            (OakExposureSettings.anti_banding,          self._on_anti_banding),
            (OakExposureSettings.exposure_compensation, self._on_exposure_compensation),
            (OakExposureSettings.auto_exposure,         self._on_auto_exposure_switch),
            (OakExposureSettings.auto_exposure_lock,    self._on_exposure_lock),
            (OakExposureSettings.exposure,              self._on_exposure),
            (OakExposureSettings.iso,                   self._on_exposure),
            (OakExposureSettings.exposure_region,       self._on_exposure_region),
        ]
        for field, callback in self._bindings:
            exposure.bind(field, callback)
        self._on_anti_banding()
        self._on_exposure_compensation()
        self._on_auto_exposure()
        self._on_exposure_region()

    def close(self) -> None:
        for field, callback in self._bindings:
            self.exposure.unbind(field, callback)
        self._bindings = []

    def readback(self, frame: dai.ImgFrame) -> None:
        """What the sensor uses now, into the `_used` fields."""
        sensor: SensorReading = sensor_reading(frame)
        self._in_use = (sensor.exposure, sensor.iso)
        self.exposure.exposure_used = sensor.exposure
        self.exposure.iso_used = sensor.iso

    def _send(self, ctrl: dai.CameraControl) -> None:
        try:
            self.control.send(ctrl)
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'camera control not sent: {exc}')

    def _on_anti_banding(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAntiBandingMode(ANTI_BANDING_MODES[self.exposure.anti_banding])     # pyright: ignore[reportArgumentType]  (depthai 2's stub: CameraControl.AntiBandingMode is RawCameraControl's)
        self._send(ctrl)

    def _on_exposure_compensation(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureCompensation(self.exposure.exposure_compensation)
        self._send(ctrl)

    def _on_auto_exposure_switch(self, value=None) -> None:
        """Auto exposure switched by the user: off, the values in use become the manual ones, so the image holds."""
        in_use: tuple[int, int] | None = self._in_use
        if not self.exposure.auto_exposure and in_use is not None:
            self.exposure.exposure, self.exposure.iso = in_use
        self._on_auto_exposure()

    def _on_auto_exposure(self, value=None) -> None:
        if self.exposure.auto_exposure:
            ctrl = dai.CameraControl()
            ctrl.setAutoExposureEnable()
            self._send(ctrl)
            self._on_exposure_lock()
        else:
            self._on_exposure()

    def _on_exposure_lock(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureLock(self.exposure.auto_exposure_lock)
        self._send(ctrl)

    def _on_exposure(self, value=None) -> None:
        if self.exposure.auto_exposure:
            return
        ctrl = dai.CameraControl()
        ctrl.setManualExposure(self.exposure.exposure, self.exposure.iso)
        self._send(ctrl)

    def _on_exposure_region(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureRegion(*sensor_region(self.exposure.exposure_region, self._to_sensor, self._sensor_size))
        self._send(ctrl)
