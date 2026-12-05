"""What an OAK reports for one frame, off its `ImgFrame`, the same on depthai 2 and 3."""

import depthai as dai

from .. import FrameReadings


def frame_readings(frame: dai.ImgFrame, tilt: float, roll: float) -> FrameReadings:
    """The frame's readings: the IMU's `tilt` and `roll` (°) given, and the exposure (µs) and ISO it was taken with."""
    return FrameReadings(tilt, roll, int(frame.getExposureTime().total_seconds() * 1000000), frame.getSensitivity())
