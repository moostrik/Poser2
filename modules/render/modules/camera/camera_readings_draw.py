"""CameraReadingsDraw: one camera's status, its frame rate and its tilt and roll error, over that camera's own view."""

import math

from modules.gl import Text
from modules.camera import CameraStatus, HasCameraStatus
from modules.utils import Color, Verdict

from ...layer_base import LayerBase

_MARGIN_PX: float = 6.0
_GAP_PX: float = 8.0

_OK_COLOR:         Color = Color(1.0, 1.0, 1.0)
_OFF_COLOR:        Color = Color(1.0, 0.25, 0.25)
_UNMEASURED_COLOR: Color = Color(0.6, 0.6, 0.6)
_BACKGROUND:       Color = Color(0.0, 0.0, 0.0, 0.6)


class CameraReadingsDraw(LayerBase):
    """Boxed labels in the view's top-left corner, from the camera's status: the video frame rate, red when its
    video is off; then the signed tilt and roll error (measured − corrected), both red when the IMU part is off
    ("bumped"). A camera without an IMU reading shows `no IMU` in place of tilt and roll.

    Owns no FBO: it draws into whatever viewport is current when `draw()` is called, which must be
    this camera's view, sized by the last `allocate`.
    """

    def __init__(self, source: HasCameraStatus) -> None:
        """`source`: the camera, asked its status."""
        self._source: HasCameraStatus = source
        self._text: Text = Text()
        self._width: int = 1
        self._height: int = 1

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self._text.allocate()
        self._width = max(1, width)
        self._height = max(1, height)

    def deallocate(self) -> None:
        self._text.deallocate()

    def update(self) -> None:
        pass

    def draw(self) -> None:
        status: CameraStatus = self._source.status()
        fps_color = _OFF_COLOR if status.parts.get('video', Verdict.GREY) > Verdict.GREEN else _OK_COLOR
        x: float = self._label(_MARGIN_PX, f'{status.fps:.1f} fps', fps_color) + _GAP_PX

        if status.deviation is None:
            self._label(x, 'no IMU', _UNMEASURED_COLOR)
            return
        tilt, roll = status.deviation

        imu_color: Color = _OFF_COLOR if status.parts.get('imu', Verdict.GREY) > Verdict.GREEN else _OK_COLOR
        x = self._label(x, self._reading('T', tilt), self._deviation_color(tilt, imu_color)) + _GAP_PX
        self._label(x, self._reading('R', roll), self._deviation_color(roll, imu_color))

    @staticmethod
    def _reading(axis: str, value: float) -> str:
        return f'{axis} --' if math.isnan(value) else f'{axis} {value:+.1f}°'

    @staticmethod
    def _deviation_color(value: float, imu_color: Color) -> Color:
        return _UNMEASURED_COLOR if math.isnan(value) else imu_color

    def _label(self, x: float, text: str, color: Color) -> float:
        """Draw one boxed label with its left edge at ``x``; return its right edge."""
        width, _ = self._text.measure_text(text)
        self._text.draw_box_text(x, _MARGIN_PX, text, color, _BACKGROUND, self._width, self._height)
        return x + width + 2 * Text.BOX_PADDING
