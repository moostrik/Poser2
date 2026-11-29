"""The color frame's lens off the calibration: the part of the sensor asked for, and the lens scaled to the frame. Runs
without a device, on a depthai 3 install (`.venv`)."""

import unittest
from unittest.mock import MagicMock

import depthai as dai
import numpy as np

from modules.camera.oak4.calibration import centered_part, read_frame_lens

SENSOR: tuple[int, int] = (4000, 3000)
FX, FY, CX, CY = 2242.0774, 2241.6304, 2005.6118, 1541.0380         # one OAK-4-PRO-W's IMX586
SOCKET: dai.CameraBoardSocket = dai.CameraBoardSocket.CAM_A


def device() -> MagicMock:
    """A device whose calibration answers as depthai's does for a part of the sensor: its corner off the center."""
    calibration = MagicMock()
    calibration.getDefaultIntrinsics.return_value = ([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]], *SENSOR)
    calibration.getCameraIntrinsics.side_effect = lambda _socket, _w, _h, left_top, _right_bottom: [
        [FX, 0.0, CX - left_top.x], [0.0, FY, CY - left_top.y], [0.0, 0.0, 1.0]]
    return MagicMock(**{'readCalibration.return_value': calibration})


class FrameLensTest(unittest.TestCase):
    def test_a_part_is_centered_and_as_large_as_the_frame_s_aspect_allows(self) -> None:
        np.testing.assert_allclose(centered_part(SENSOR, (992, 800)), (140.0, 0.0, 3860.0, 3000.0))
        np.testing.assert_allclose(centered_part(SENSOR, (1280, 720)), (0.0, 375.0, 4000.0, 2625.0))

    def test_the_lens_is_the_one_the_delivered_frames_carry(self) -> None:
        # each size's frame off this camera, as its transformation gave its lens
        for size, lens in (((896, 720), (538.0986, 537.9913, 449.3468, 369.8491)),
                           ((992, 800), (597.8873, 597.7681, 497.4965, 410.9435)),
                           ((1344, 1072), (801.1691, 801.0093, 674.0053, 550.6643)),
                           ((2704, 2160), (1614.2957, 1613.9738, 1356.0404, 1109.5474))):
            with self.subTest(size=size):
                read = read_frame_lens(device(), SOCKET, size)
                assert read is not None
                np.testing.assert_allclose((read[0][0], read[1][1], read[0][2], read[1][2]), lens, atol=2e-4)
                self.assertEqual(read[2], [0.0, 0.0, 1.0])

    def test_without_a_calibration_there_is_none(self) -> None:
        broken = MagicMock(**{'readCalibration.side_effect': RuntimeError('empty')})
        with self.assertLogs('modules.camera.oak4.calibration', 'WARNING'):
            self.assertIsNone(read_frame_lens(broken, SOCKET, (992, 800)))


if __name__ == '__main__':
    unittest.main()
