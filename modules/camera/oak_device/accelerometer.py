"""The OAKs' accelerometer: the rate it reports at and its samples as both depthai versions hand them, which the
camera's `ImuReadout` takes."""

from typing import Any

IMU_RATE_HZ: int = 5


def accelerometer_samples(msg: Any) -> list[tuple[float, float, float]]:
    """An IMU message's accelerometer samples (x, y, z), as both depthai versions hand them."""
    return [(p.acceleroMeter.x, p.acceleroMeter.y, p.acceleroMeter.z) for p in msg.packets]
