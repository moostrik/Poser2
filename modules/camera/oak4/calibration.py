"""The delivered color frame's lens, from the OAK4's factory calibration."""

import logging

import depthai as dai

logger = logging.getLogger(__name__)


def centered_part(sensor: tuple[int, int], size: tuple[int, int]) -> tuple[float, float, float, float]:
    """The part of the sensor, (left, top, right, bottom) px, a frame of `size` is cut from: the most of it at the
    frame's aspect, centered, as `ImgResizeMode.CROP` takes it."""
    scale: float = max(size[0] / sensor[0], size[1] / sensor[1])
    width, height = size[0] / scale, size[1] / scale
    left, top = (sensor[0] - width) / 2.0, (sensor[1] - height) / 2.0
    return left, top, left + width, top + height


def read_frame_lens(device: dai.Device, socket: dai.CameraBoardSocket, size: tuple[int, int],
                    device_id: str = '') -> list[list[float]] | None:
    """The lens (3x3, px) of the cropped, undistorted color frame of `size`, from this unit's factory calibration; None
    when the device carries none. It is asked for the part of the sensor the frame is cut from, at the calibration's
    own size, and scaled: at the frame's size the call leaves the width's crop out of cx."""
    try:
        calibration: dai.CalibrationHandler = device.readCalibration()
        _, width, height = calibration.getDefaultIntrinsics(socket)
        left, top, right, bottom = centered_part((width, height), size)
        part: list[list[float]] = calibration.getCameraIntrinsics(socket, width, height, dai.Point2f(left, top), dai.Point2f(right, bottom))
    except Exception as exc:
        logger.warning(f'{device_id} has no lens calibration: {exc}')
        return None
    scale: float = size[0] / (right - left)
    return [[value * scale for value in part[0]], [value * scale for value in part[1]], list(part[2])]
