"""A camera's settings and its parts' groups: each carries its own readings beside its settings."""

from enum import IntEnum

from modules.settings import BaseSettings, Field, Widget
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


class StreamSettings(BaseSettings):
    """A stream measured against a requested rate, a camera's video or depth or a model's results: its verdict and the
    rate and latency it is measured at. A part that makes a stream extends it with its own settings."""
    reason:         Field[str]   = Field("", access=Field.DISPLAY, visible=False, description="Why the rate is off: the measured rate against the requested")
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status, reason=reason,
                                           description="The measured rate within its tolerance of the requested rate; gray without one")
    fps:            Field[float] = Field(0.0, access=Field.DISPLAY, description="Measured rate (/s)")
    latency:        Field[float] = Field(float('nan'), access=Field.DISPLAY, unit="ms", description="Capture to the stream's item, average (ms)")


class ImuReadoutSettings(BaseSettings):
    """What an IMU says, a played recording's included: its verdict on the mount and its measured tilt and roll, NaN
    until measured and on a board without an IMU."""
    reason:         Field[str]   = Field("", access=Field.DISPLAY, visible=False, description="Why the camera is off its correction: bumped, by how much")
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status, reason=reason,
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
    reason:         Field[str]   = Field("", access=Field.DISPLAY, visible=False, description="Why the camera is off: not running, or its parts' reasons")
    health:         Field[Verdict] = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status, reason=reason,
                                           description="Red not running, else its worst part")
    running:        Field[bool]  = Field(False, access=Field.DISPLAY, description="The camera is open and streaming, or its recording plays")


class CameraSettings(SourceSettings):
    """The camera's own status as every app knows it: its verdict, whether it runs and the rate it is asked for; an
    app's camera class extends it with its camera's parts' groups."""
    requested_fps:  Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Rate asked of every stream of the camera (/s)")
