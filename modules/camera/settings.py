"""A camera's settings, a rig camera's on top (its rotation and its view), and its parts' groups: each carries its
own readings beside its settings."""

from enum import IntEnum

from modules.settings import BaseSettings, Field, Group, Widget
from modules.utils import Verdict


class Rotation(IntEnum):
    """The camera's turn about its lens axis (°), in the roll's direction."""
    DEG_0 = 0
    DEG_90 = 90
    DEG_180 = 180
    DEG_270 = 270


class Projection(IntEnum):
    """The straight image's projection, chosen by use: a panorama whose column is a bearing, or one view with
    straight lines straight."""
    CYLINDRICAL = 0
    PERSPECTIVE = 1


class ReprojectionPlacement(IntEnum):
    """Where a camera's frame is straightened: on the camera, as a device mesh or a homography, or on the PC, as a GPU
    grid in the uploader."""
    CAMERA = 0
    PC = 1


def require_placement(placement: ReprojectionPlacement, runs: set[ReprojectionPlacement], camera: str) -> None:
    """Refuses, with an error that names it, a placement other than those `camera` runs."""
    if placement not in runs:
        places: str = ' or '.join('camera' if place == ReprojectionPlacement.CAMERA else 'PC' for place in sorted(runs))
        raise ValueError(f'{camera}: reprojection_placement {placement.name} is not built; it straightens its frames '
                         f'on the {places} only')


class StreamSettings(BaseSettings):
    """A stream of a camera, the video or the depth: its verdict and the rate and latency it is measured at. A part
    that makes a stream extends it with its own settings."""
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status,
                                           description="The measured rate within its tolerance of the requested rate; gray without one")
    fps:            Field[float] = Field(0.0, access=Field.DISPLAY, description="Measured rate (/s)")
    latency:        Field[float] = Field(float('nan'), access=Field.DISPLAY, unit="ms", description="Capture to arrival on the PC, average (ms)")


class ImuReadoutSettings(BaseSettings):
    """What an IMU says, a played recording's included: its verdict on the mount and its measured tilt and roll, NaN
    until measured and on a board without an IMU."""
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status,
                                           description="The measured tilt and roll at the correction; amber when the camera was bumped")
    tilt_measured:  Field[float] = Field(float('nan'), access=Field.DISPLAY, description="Up-tilt (°) from the camera's own IMU, less its zero offset")
    roll_measured:  Field[float] = Field(float('nan'), access=Field.DISPLAY, description="Roll (°) about the optical axis, less its zero offset; holds the rotation")


class ImuSettings(ImuReadoutSettings):
    """A rig camera's IMU: what it says, and its zero offset, what this unit's IMU reads when the camera is level,
    taken off every reading: the IMU readout's live, a device warp's at its next open."""
    # No min/max, so the panel shows a number box: it is typed in or zeroed, never dragged.
    zero_tilt:      Field[float] = Field(0.0, block=True, description="Tilt (°) this unit's IMU reads when the camera is level")
    zero_roll:      Field[float] = Field(0.0, description="Roll (°) this unit's IMU reads when the camera is level")


class SourceSettings(BaseSettings):
    """What every camera, a played recording included, says of itself: its verdict and whether it runs."""
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status,
                                           description="Red not running, amber on another link, else its worst part")
    running:        Field[bool]  = Field(False, access=Field.DISPLAY, description="The camera is open and streaming, or its recording plays")


class CameraSettings(SourceSettings):
    """The camera as every app knows it: its verdict, its rotation and its mirror; a backend's settings extend it
    with its parts' groups."""
    rotation:       Field[Rotation] = Field(Rotation.DEG_0, access=Field.INIT, block=True, description="Camera turned about its lens axis (°)")
    mirror:         Field[bool]  = Field(False, access=Field.INIT, description="Mirror the straight image left to right")
    projection:     Field[Projection] = Field(Projection.PERSPECTIVE, access=Field.INIT,
                                         description="Straight image: CYLINDRICAL, a column a bearing; PERSPECTIVE, straight lines straight")


class RigCameraSettings(CameraSettings):
    """A camera of a tracking rig, as the tracker and the render know it: its rate, its rotation, its field and its
    IMU."""
    # Relayed down from the camera group so the warp can turn a tilt into pixels.
    fov:          Field[float] = Field(127.0, access=Field.INIT,
                                         description="Azimuth span (°) of a CYLINDRICAL strip, quoted for the full sensor width; PERSPECTIVE takes the lens")
    view_tilt:     Field[float] = Field(0.0, access=Field.INIT,
                                         description="Where the straight image looks (°), positive = up")
    tilt_correction: Field[bool] = Field(True, access=Field.INIT,
                                         description="Straighten the frames for the IMU's tilt and roll; off: the view at view_tilt, roll 0")

    requested_fps:  Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT, block=True, description="Rate asked of every stream of the camera (/s)")
    frame_height:  Field[int]   = Field(0, min=0, step=16, access=Field.INIT,
                                         description="Rows of a warped frame (px); 0 = the sensor mode's rows")

    imu:          Group[ImuSettings]  = Group(ImuSettings, last=True, description="The camera's IMU: its mount")
