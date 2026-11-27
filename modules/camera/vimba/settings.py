"""One Vimba camera's settings: the contract's `CameraSettings` plus the features of the camera
(Allied Vision Mako G-125C over GigE). Pure data; `SensorControl` writes the features to the camera."""

from .. import CameraSettings
from modules.settings import Field, Widget


class VimbaCameraSettings(CameraSettings):
    """One Vimba camera: the camera's settings, with its rate and mirror live, and its exposure, gain, white
    balance and color features."""
    user_set:       Field[str]   = Field('', access=Field.INIT, description="User set loaded from the camera's flash at open; empty loads none")
    mirror:         Field[bool]  = Field(False, description="Mirror the straight image left to right")
    fps:            Field[float] = Field(30.0, min=1.0, max=30.0, step=1.0, description="Frames per second asked of the camera; an exposure longer than a frame lowers it")

    dropped_frames:    Field[int]   = Field(0, access=Field.READ, newline=True, description="Frames that arrived incomplete and were skipped, since the start")

    # exposure and gain: auto lengthens the exposure first (up to its max), then adds gain; under auto each holds what
    # the camera uses
    target_brightness: Field[int]   = Field(40, min=0, max=100, step=1, newline=True, description="Brightness that auto exposure and auto gain aim for (0-100)")

    exposure:          Field[float] = Field(33000.0, min=12.0, max=50000.0, step=100.0, access=Field.READWRITE, newline=True, description="Exposure time (µs)")
    auto_exposure:     Field[bool]  = Field(False, widget=Widget.switch, description="Automatic exposure time")
    exposure_max:      Field[float] = Field(33000.0, min=12.0, max=50000.0, step=100.0, description="Longest exposure time auto may use, in µs")

    gain:              Field[float] = Field(0.0, min=0.0, max=30.0, step=0.1, access=Field.READWRITE, newline=True, description="Gain (dB)")
    auto_gain:         Field[bool]  = Field(False, widget=Widget.switch, description="Automatic gain")
    gain_max:          Field[float] = Field(15.0, min=0.0, max=30.0, step=0.1, description="Most gain auto may add, in dB")

    balance_red:       Field[float] = Field(1.0, min=0.5, max=4.0, step=0.01, access=Field.READWRITE, newline=True, description="White balance red ratio")
    balance_blue:      Field[float] = Field(1.0, min=0.5, max=4.0, step=0.01, access=Field.READWRITE, description="White balance blue ratio")
    auto_balance:      Field[bool]  = Field(False, widget=Widget.switch, description="Continuous automatic white balance")
    measure_balance:   Field[bool]  = Field(False, widget=Widget.button, description="Measure the white balance once and keep it (auto off)")

    saturation:    Field[float]     = Field(1.0, min=0.0, max=2.0, step=0.01, newline=True, description="Color saturation (1 = unchanged)")
    hue:           Field[float]     = Field(0.0, min=-40.0, max=40.0, step=0.5, description="Hue rotation in degrees")
    gamma:         Field[float]     = Field(1.0, min=0.25, max=4.0, step=0.01, description="Gamma (1 = linear)")
