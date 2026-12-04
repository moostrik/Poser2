"""The OAKs' accelerometer samples, as both depthai versions hand them. Runs without a device, on depthai 2 or 3."""

import unittest
from types import SimpleNamespace

from modules.camera.oak_device import accelerometer_samples


class TestAccelerometer(unittest.TestCase):
    def test_an_imu_message_s_samples(self) -> None:
        packet = SimpleNamespace(acceleroMeter=SimpleNamespace(x=0.1, y=9.8, z=-0.2))
        self.assertEqual(accelerometer_samples(SimpleNamespace(packets=[packet, packet])), [(0.1, 9.8, -0.2)] * 2)


if __name__ == '__main__':
    unittest.main()
