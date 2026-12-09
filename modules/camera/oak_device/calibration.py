"""What an open OAK reads from its factory calibration: its IMU's orientation against the camera."""

import logging

import depthai as dai

logger = logging.getLogger(__name__)


def imu_rotation_to_camera(device: dai.Device, socket: dai.CameraBoardSocket,
                           device_id: str = '') -> list[list[float]] | None:
    """The IMU-to-camera extrinsics for this socket, 4x4, None if the board does not relate them. The readout
    applies them, and the board's own turn (`ImuReadout`'s `board_roll`) after them."""
    try:
        matrix = device.readCalibration().getImuToCameraExtrinsics(socket)
        rotation = [[round(value, 4) for value in row[:3]] for row in matrix[:3]]
        logger.debug(f'{device_id} IMU-to-camera rotation {rotation}')
        return matrix
    except Exception as exc:
        logger.debug(f'{device_id} no IMU-to-camera extrinsics ({exc}): the readout takes the IMU frame as the camera\'s')
        return None
