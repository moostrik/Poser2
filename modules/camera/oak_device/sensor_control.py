"""The OAK sensors' controls, the same on both OAKs: their settings written to the device, the auto values read back
off the frames, on depthai 2 and 3 alike."""

import logging
import math
from collections.abc import Callable
from typing import Any, Protocol

import depthai as dai

from modules.settings import BaseSettings, Field
from modules.utils import Rect

from .. import FrameReadings

from .frame_readings import frame_readings
from .sensor_settings import AntiBanding, ColorSensorSettings, IrLightSettings, SensorSettings

logger = logging.getLogger(__name__)

ANTI_BANDING_MODES: dict[AntiBanding, dai.CameraControl.AntiBandingMode] = {
    AntiBanding.OFF: dai.CameraControl.AntiBandingMode.OFF,
    AntiBanding.MAINS_50_HZ: dai.CameraControl.AntiBandingMode.MAINS_50_HZ,
    AntiBanding.MAINS_60_HZ: dai.CameraControl.AntiBandingMode.MAINS_60_HZ,
}

ToSensor = Callable[[float, float], tuple[float, float]]     # a fraction of the delivered frame to the sensor's pixels


class ControlQueue(Protocol):
    """The host's end of a sensor's control input, depthai 2's or 3's."""
    def send(self, msg: dai.CameraControl) -> None: ...


def sensor_region(region: Rect, to_sensor: ToSensor, sensor_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """A region of the frame as the camera delivers it, in fractions of it, as the sensor pixels
    `setAutoExposureRegion` takes: (x, y, width, height), the box round its four corners, inside the sensor of
    `sensor_size`."""
    corners = [to_sensor(x, y) for x in (region.x, region.x + region.width) for y in (region.y, region.y + region.height)]
    width, height = sensor_size
    xs = [min(max(x, 0.0), width) for x, _ in corners]
    ys = [min(max(y, 0.0), height) for _, y in corners]
    x0, y0 = min(xs), min(ys)
    return (round(x0), round(y0), round(max(xs) - x0), round(max(ys) - y0))


class SensorControl:
    """One sensor's settings bound to its open device's control queue: every value sent once on construction, the
    exposure region once `place_exposure_region` says where the delivered frame lies on the sensor, the values in use
    read back off each frame into the `_used` fields; auto exposure switched off takes over the values in use as the
    manual ones. `close()` unbinds."""

    def __init__(self, sensor: SensorSettings, control: ControlQueue) -> None:
        self.sensor: SensorSettings = sensor
        self.control: ControlQueue = control
        self._to_sensor: ToSensor | None = None
        self._sensor_size: tuple[int, int] = (0, 0)
        self._read_back: bool = False           # a frame has told the values in use
        self._bindings: list[tuple[BaseSettings, Field[Any], Callable[..., None]]] = []
        self._bind(sensor, [
            (SensorSettings.auto_exposure,         self._on_auto_exposure_switch),
            (SensorSettings.exposure,              self._on_exposure),
            (SensorSettings.iso,                   self._on_exposure),
            (SensorSettings.auto_exposure_lock,    self._on_exposure_lock),
            (SensorSettings.exposure_compensation, self._on_exposure_compensation),
            (SensorSettings.anti_banding,          self._on_anti_banding),
            (SensorSettings.exposure_region,       self._on_exposure_region),
        ])
        self._apply()

    def close(self) -> None:
        for settings, field, callback in self._bindings:
            settings.unbind(field, callback)
        self._bindings = []

    def place_exposure_region(self, to_sensor: ToSensor, sensor_size: tuple[int, int]) -> None:
        """Where the delivered frame lies on the sensor of `sensor_size`; the exposure region goes out through it."""
        self._to_sensor = to_sensor
        self._sensor_size = sensor_size
        self._on_exposure_region()

    def readback(self, frame: dai.ImgFrame) -> None:
        """What the sensor uses now, into the `_used` fields."""
        readings: FrameReadings = frame_readings(frame, math.nan, math.nan)
        self.sensor.exposure_used = readings.exposure
        self.sensor.iso_used = readings.iso
        self._read_back = True

    def _bind(self, settings: BaseSettings, bindings: list[tuple[Field[Any], Callable[..., None]]]) -> None:
        for field, callback in bindings:
            settings.bind(field, callback)
            self._bindings.append((settings, field, callback))

    def _apply(self) -> None:
        """Every current value, once, after the open: what auto exposure works within first, then auto exposure."""
        self._on_anti_banding()
        self._on_exposure_compensation()
        self._on_auto_exposure()
        self._on_exposure_region()

    def _send(self, ctrl: dai.CameraControl) -> None:
        try:
            self.control.send(ctrl)
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'camera control not sent: {exc}')

    def _on_auto_exposure_switch(self, value=None) -> None:
        """Auto exposure switched by the user: off, the values in use become the manual ones, so the image holds."""
        if not self.sensor.auto_exposure and self._read_back:
            self.sensor.exposure = self.sensor.exposure_used
            self.sensor.iso = self.sensor.iso_used
        self._on_auto_exposure()

    def _on_auto_exposure(self, value=None) -> None:
        if self.sensor.auto_exposure:
            ctrl = dai.CameraControl()
            ctrl.setAutoExposureEnable()
            self._send(ctrl)
            self._on_exposure_lock()
        else:
            self._on_exposure()

    def _on_exposure(self, value=None) -> None:
        if self.sensor.auto_exposure:
            return
        ctrl = dai.CameraControl()
        ctrl.setManualExposure(self.sensor.exposure, self.sensor.iso)
        self._send(ctrl)

    def _on_exposure_lock(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureLock(self.sensor.auto_exposure_lock)
        self._send(ctrl)

    def _on_exposure_compensation(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureCompensation(self.sensor.exposure_compensation)
        self._send(ctrl)

    def _on_anti_banding(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAntiBandingMode(ANTI_BANDING_MODES[self.sensor.anti_banding])
        self._send(ctrl)

    def _on_exposure_region(self, value=None) -> None:
        if self._to_sensor is None:
            return
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureRegion(*sensor_region(self.sensor.exposure_region, self._to_sensor, self._sensor_size))
        self._send(ctrl)


class ColorSensorControl(SensorControl):
    """A color sensor's settings bound to its open device: every sensor's, and its white balance and image
    controls."""

    def __init__(self, sensor: ColorSensorSettings, control: ControlQueue) -> None:
        self.color: ColorSensorSettings = sensor        # set before the base class sends them all
        super().__init__(sensor, control)
        self._bind(sensor, [
            (ColorSensorSettings.auto_balance,      self._on_auto_balance_switch),
            (ColorSensorSettings.balance,           self._on_balance),
            (ColorSensorSettings.auto_balance_lock, self._on_balance_lock),
            (ColorSensorSettings.brightness,        self._on_brightness),
            (ColorSensorSettings.contrast,          self._on_contrast),
            (ColorSensorSettings.saturation,        self._on_saturation),
            (ColorSensorSettings.luma_denoise,      self._on_luma_denoise),
            (ColorSensorSettings.chroma_denoise,    self._on_chroma_denoise),
            (ColorSensorSettings.sharpness,         self._on_sharpness),
        ])

    def readback(self, frame: dai.ImgFrame) -> None:
        self.color.balance_used = frame.getColorTemperature()
        super().readback(frame)

    def _apply(self) -> None:
        super()._apply()
        self._on_auto_balance()
        self._on_brightness()
        self._on_contrast()
        self._on_saturation()
        self._on_luma_denoise()
        self._on_chroma_denoise()
        self._on_sharpness()

    def _on_auto_balance_switch(self, value=None) -> None:
        """Auto white balance switched by the user: off, the balance in use becomes the manual one."""
        if not self.color.auto_balance and self._read_back:
            self.color.balance = self.color.balance_used
        self._on_auto_balance()

    def _on_auto_balance(self, value=None) -> None:
        if self.color.auto_balance:
            ctrl = dai.CameraControl()
            ctrl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
            self._send(ctrl)
            self._on_balance_lock()
        else:
            self._on_balance()

    def _on_balance(self, value=None) -> None:
        if self.color.auto_balance:
            return
        ctrl = dai.CameraControl()
        ctrl.setManualWhiteBalance(self.color.balance)
        self._send(ctrl)

    def _on_balance_lock(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setAutoWhiteBalanceLock(self.color.auto_balance_lock)
        self._send(ctrl)

    def _on_brightness(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setBrightness(self.color.brightness)
        self._send(ctrl)

    def _on_contrast(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setContrast(self.color.contrast)
        self._send(ctrl)

    def _on_saturation(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setSaturation(self.color.saturation)
        self._send(ctrl)

    def _on_luma_denoise(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setLumaDenoise(self.color.luma_denoise)
        self._send(ctrl)

    def _on_chroma_denoise(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setChromaDenoise(self.color.chroma_denoise)
        self._send(ctrl)

    def _on_sharpness(self, value=None) -> None:
        ctrl = dai.CameraControl()
        ctrl.setSharpness(self.color.sharpness)
        self._send(ctrl)


class LightDevice(Protocol):
    """An open device's IR lights, depthai 2's or 3's."""
    def setIrLaserDotProjectorIntensity(self, intensity: float, mask: int = ...) -> bool: ...
    def setIrFloodLightIntensity(self, intensity: float, mask: int = ...) -> bool: ...


class IrDevice(LightDevice, Protocol):
    """An open device that names its IR light drivers, depthai 2's or 3's."""
    def getIrDrivers(self) -> list[tuple[str, int, int]]: ...


def has_ir_lights(device: IrDevice) -> bool:
    """Whether the open device has IR lights; False where it cannot say (logged)."""
    try:
        return bool(device.getIrDrivers())
    except Exception as exc:
        logger.warning(f'IR lights not found: {exc}')
        return False


class IrLightControl:
    """The device's IR lights bound to their settings: set once on construction; `close()` unbinds and turns them
    off, as they would stay lit."""

    def __init__(self, lights: IrLightSettings, device: LightDevice) -> None:
        self.lights: IrLightSettings = lights
        self.device: LightDevice = device
        self._bindings: list[tuple[Field[Any], Callable[..., None]]] = [
            (IrLightSettings.dot_projector, self._on_dot_projector),
            (IrLightSettings.flood_light,   self._on_flood_light),
        ]
        for field, callback in self._bindings:
            lights.bind(field, callback)
        self._on_dot_projector()
        self._on_flood_light()

    def close(self) -> None:
        for field, callback in self._bindings:
            self.lights.unbind(field, callback)
        self._bindings = []
        self._set(self.device.setIrLaserDotProjectorIntensity, 0.0)
        self._set(self.device.setIrFloodLightIntensity, 0.0)

    def _on_dot_projector(self, value=None) -> None:
        self._set(self.device.setIrLaserDotProjectorIntensity, self.lights.dot_projector)

    def _on_flood_light(self, value=None) -> None:
        self._set(self.device.setIrFloodLightIntensity, self.lights.flood_light)

    def _set(self, setter: Callable[[float], object], intensity: float) -> None:
        try:
            setter(intensity)
        except Exception as exc:                    # a closing device, or one without the light
            logger.warning(f'IR light not set: {exc}')
