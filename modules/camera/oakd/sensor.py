"""The OAK-D's sensors: the depthai mode behind each resolution label, and the ranges of their exposure and ISO."""

from depthai import MonoCameraProperties, ColorCameraProperties

from ..geometry import CameraResolution

# The OAK-D's sensors' exposure (µs) and ISO, in the `CameraControl` docs.
EXPOSURE_RANGE: tuple[int, int] = (1000, 33000)
ISO_RANGE:      tuple[int, int] = ( 100, 1600 )

# The depthai 2.30 modes behind the labels; which sensor has which label is `MONO_RESOLUTIONS`, `COLOR_RESOLUTIONS`.
MONO_MODES: dict[CameraResolution, MonoCameraProperties.SensorResolution] = {
    CameraResolution.P720: MonoCameraProperties.SensorResolution.THE_720_P,
    CameraResolution.P800: MonoCameraProperties.SensorResolution.THE_800_P,
}

COLOR_MODES: dict[CameraResolution, ColorCameraProperties.SensorResolution] = {
    CameraResolution.P720:  ColorCameraProperties.SensorResolution.THE_720_P,
    CameraResolution.P800:  ColorCameraProperties.SensorResolution.THE_800_P,
    CameraResolution.P1080: ColorCameraProperties.SensorResolution.THE_1080_P,
    CameraResolution.P2160: ColorCameraProperties.SensorResolution.THE_4_K,
}


def mono_mode(resolution: CameraResolution) -> MonoCameraProperties.SensorResolution:
    """The depthai mono sensor mode for this label."""
    return MONO_MODES[resolution]


def color_mode(resolution: CameraResolution) -> ColorCameraProperties.SensorResolution:
    """The depthai color sensor mode for this label."""
    return COLOR_MODES[resolution]
