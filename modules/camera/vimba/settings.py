"""One Vimba camera's settings: the contract's `SourceSettings` plus the features of the camera
(Allied Vision Mako G-125C over GigE), its sensor's in their own group. Pure data; `SensorControl` writes the features
to the camera."""

from .. import Rotation, SourceSettings, StreamSettings
from modules.settings import Field, Group, Widget


class VimbaSensorSettings(StreamSettings):
    """A Vimba camera's sensor: the video it makes, and its exposure, gain, white balance and color features."""
    # exposure and gain: auto lengthens the exposure first (up to its limit), then adds gain; each `_used` field holds
    # what the camera uses now, and switching auto off takes it over as the manual value
    target_brightness:   Field[int]   = Field(40, min=0, max=100, step=1, block=True, description="Brightness that auto exposure and auto gain aim for (0-100)")

    exposure:            Field[float] = Field(33000.0, min=12.0, max=50000.0, step=100.0, block=True, description="Exposure time (µs)")
    exposure_used:       Field[float] = Field(0.0, access=Field.DISPLAY, saved=False, description="Exposure time the camera uses now (µs)")
    auto_exposure:       Field[bool]  = Field(False, description="Automatic exposure time")
    auto_exposure_limit: Field[float] = Field(33000.0, min=12.0, max=50000.0, step=100.0, description="Longest exposure time auto may use, in µs")

    gain:                Field[float] = Field(0.0, min=0.0, max=30.0, step=0.1, block=True, description="Gain (dB)")
    gain_used:           Field[float] = Field(0.0, access=Field.DISPLAY, saved=False, description="Gain the camera uses now (dB)")
    auto_gain:           Field[bool]  = Field(False, description="Automatic gain")
    auto_gain_limit:     Field[float] = Field(15.0, min=0.0, max=30.0, step=0.1, description="Most gain auto may add, in dB")

    balance_red:         Field[float] = Field(1.0, min=0.5, max=4.0, step=0.01, block=True, description="White balance red ratio")
    balance_red_used:    Field[float] = Field(0.0, access=Field.DISPLAY, saved=False, description="White balance red ratio the camera uses now")
    balance_blue:        Field[float] = Field(1.0, min=0.5, max=4.0, step=0.01, description="White balance blue ratio")
    balance_blue_used:   Field[float] = Field(0.0, access=Field.DISPLAY, saved=False, description="White balance blue ratio the camera uses now")
    auto_balance:        Field[bool]  = Field(False, description="Continuous automatic white balance")
    measure_balance:     Field[bool]  = Field(False, widget=Widget.button, description="Measure the white balance once and keep it (auto off)")

    saturation:    Field[float]     = Field(1.0, min=0.0, max=2.0, step=0.01, block=True, description="Color saturation (1 = unchanged)")
    hue:           Field[float]     = Field(0.0, min=-40.0, max=40.0, step=0.5, description="Hue rotation in degrees")
    gamma:         Field[float]     = Field(1.0, min=0.25, max=4.0, step=0.01, description="Gamma (1 = linear)")


class VimbaCameraSettings(SourceSettings):
    """One Vimba camera: what every camera says of itself, its rotation, its mirror and its rate, both live, and its
    sensor."""
    rotation:       Field[Rotation] = Field(Rotation.DEG_0, access=Field.INIT, block=True, description="Camera turned about its lens axis (°)")
    mirror:         Field[bool]  = Field(False, description="Mirror the straight image left to right")
    user_set:       Field[str]   = Field('', access=Field.INIT, description="User set loaded from the camera's flash at open; empty loads none")
    requested_fps:  Field[float] = Field(30.0, min=1.0, max=30.0, step=1.0, description="Rate asked of the camera (/s); an exposure longer than a frame lowers it")

    sensor:         Group[VimbaSensorSettings] = Group(VimbaSensorSettings, description="The sensor's video, exposure, gain, white balance and color")
