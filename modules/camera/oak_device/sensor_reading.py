"""What an OAK's sensor reports for one frame, off its `ImgFrame`, the same on depthai 2 and 3."""

import depthai as dai

from .. import SensorReading


def sensor_reading(frame: dai.ImgFrame) -> SensorReading:
    """The exposure (µs) and ISO the frame was taken with."""
    return SensorReading(int(frame.getExposureTime().total_seconds() * 1000000), frame.getSensitivity())
