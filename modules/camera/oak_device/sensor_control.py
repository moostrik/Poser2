"""The OAK sensors' controls the same on both OAKs, on depthai 2 and 3 alike: what both exposure controls take, the
color control (its settings written to the device, the balance in use read back off the frames), and the IR
lights'."""

import logging
from collections.abc import Callable
from typing import Any, Protocol

import depthai as dai

from modules.settings import Field
from modules.utils import Rect

from .sensor_settings import AntiBanding, ColorSettings, IrLightSettings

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


class ColorControl:
    """A color sensor's white balance and image bound to its open device's control queue: every value sent once on
    construction, the balance in use read back off each frame into `balance_used`; auto white balance switched off
    takes over the balance in use as the manual one. `close()` unbinds."""

    def __init__(self, color: ColorSettings, control: ControlQueue) -> None:
        self.color: ColorSettings = color
        self.control: ControlQueue = control
        self._in_use: int | None = None         # the balance the last frame told (K)
        self._bindings: list[tuple[Field[Any], Callable[..., None]]] = [
            (ColorSettings.auto_balance,      self._on_auto_balance_switch),
            (ColorSettings.auto_balance_lock, self._on_balance_lock),
            (ColorSettings.balance,           self._on_balance),
            (ColorSettings.brightness,        self._on_brightness),
            (ColorSettings.contrast,          self._on_contrast),
            (ColorSettings.saturation,        self._on_saturation),
            (ColorSettings.luma_denoise,      self._on_luma_denoise),
            (ColorSettings.chroma_denoise,    self._on_chroma_denoise),
            (ColorSettings.sharpness,         self._on_sharpness),
        ]
        for field, callback in self._bindings:
            color.bind(field, callback)
        self._on_auto_balance()
        self._on_brightness()
        self._on_contrast()
        self._on_saturation()
        self._on_luma_denoise()
        self._on_chroma_denoise()
        self._on_sharpness()

    def close(self) -> None:
        for field, callback in self._bindings:
            self.color.unbind(field, callback)
        self._bindings = []

    def readback(self, frame: dai.ImgFrame) -> None:
        """The balance the sensor uses now, into `balance_used`."""
        self._in_use = frame.getColorTemperature()
        self.color.balance_used = self._in_use

    def _send(self, ctrl: dai.CameraControl) -> None:
        try:
            self.control.send(ctrl)
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'camera control not sent: {exc}')

    def _on_auto_balance_switch(self, value=None) -> None:
        """Auto white balance switched by the user: off, the balance in use becomes the manual one."""
        in_use: int | None = self._in_use
        if not self.color.auto_balance and in_use is not None:
            self.color.balance = in_use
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
