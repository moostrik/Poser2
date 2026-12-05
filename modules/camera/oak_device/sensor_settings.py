"""The OAK sensors' settings, the same on both OAKs: what every sensor has, what a color sensor has besides, and the
device's IR lights; the ranges of their controls. Pure data; `SensorControl`, `ColorSensorControl` and
`IrLightControl` write them to the device."""

from enum import IntEnum

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Rect

from .. import StreamSettings

# The control ranges in the `CameraControl` docs. Exposure and ISO are each sensor's own (`oakd/sensor.py`,
# `oak4/sensor.py`).
BALANCE_RANGE:       tuple[int, int] = (1000, 12000)
CONTRAST_RANGE:       tuple[int, int] = ( -10, 10   )
BRIGHTNESS_RANGE:     tuple[int, int] = ( -10, 10   )
LUMA_DENOISE_RANGE:   tuple[int, int] = (   0, 4    )
CHROMA_DENOISE_RANGE: tuple[int, int] = (   0, 4    )
SATURATION_RANGE:     tuple[int, int] = ( -10, 10   )
SHARPNESS_RANGE:      tuple[int, int] = (   0, 4    )
COMPENSATION_RANGE:   tuple[int, int] = (  -9, 9    )


class AntiBanding(IntEnum):
    """The mains flicker auto exposure avoids, by exposing in multiples of its half period."""
    OFF = 0
    MAINS_50_HZ = 1
    MAINS_60_HZ = 2


class SensorSettings(StreamSettings):
    """What every sensor has: the video it makes, its exposure, ISO and auto exposure, and what auto exposure works
    within; each OAK's sensor class gives exposure and ISO its sensor's ranges. `exposure` and `iso` are the user's manual values, the
    `_used` fields what the sensor uses now."""
    auto_exposure:  Field[bool] = Field(True, block=True, description="Auto exposure")
    exposure:       Field[int]  = Field(0, min=0, description="Exposure (µs)")
    exposure_used:  Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="Exposure the sensor uses now (µs)")
    iso:            Field[int]  = Field(0, min=0, description="ISO")
    iso_used:       Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="ISO the sensor uses now")
    auto_exposure_lock: Field[bool] = Field(False, block=True, description="Hold auto exposure where it is now")
    exposure_compensation: Field[int] = Field(0, min=COMPENSATION_RANGE[0], max=COMPENSATION_RANGE[1], widget=Widget.slider, description="Auto exposure target, darker or brighter")
    exposure_region: Field[Rect] = Field(Rect(0.0, 0.0, 1.0, 1.0), min=0.0, max=1.0, description="Part of the delivered frame auto exposure measures, in fractions of it")
    anti_banding:   Field[AntiBanding] = Field(AntiBanding.MAINS_50_HZ, description="Mains flicker auto exposure avoids")


class ColorSensorSettings(SensorSettings):
    """A color sensor: every sensor's settings, and its white balance and its image controls. A camera whose sensor
    group is one delivers color video."""
    auto_balance:   Field[bool] = Field(True, block=True, description="Auto white balance")
    balance:        Field[int]  = Field(BALANCE_RANGE[0], min=BALANCE_RANGE[0], max=BALANCE_RANGE[1], widget=Widget.slider, description="White balance (K)")
    balance_used:   Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="White balance the sensor uses now (K)")
    auto_balance_lock: Field[bool] = Field(False, description="Hold auto white balance where it is now")
    brightness:     Field[int]  = Field(0, min=BRIGHTNESS_RANGE[0], max=BRIGHTNESS_RANGE[1], widget=Widget.slider, block=True, description="Brightness")
    contrast:       Field[int]  = Field(0, min=CONTRAST_RANGE[0], max=CONTRAST_RANGE[1], widget=Widget.slider, description="Contrast")
    saturation:     Field[int]  = Field(0, min=SATURATION_RANGE[0], max=SATURATION_RANGE[1], widget=Widget.slider, description="Saturation")
    sharpness:      Field[int]  = Field(0, min=SHARPNESS_RANGE[0], max=SHARPNESS_RANGE[1], widget=Widget.slider, description="Sharpness")
    luma_denoise:   Field[int]  = Field(0, min=LUMA_DENOISE_RANGE[0], max=LUMA_DENOISE_RANGE[1], widget=Widget.slider, description="Luma denoise")
    chroma_denoise: Field[int]  = Field(0, min=CHROMA_DENOISE_RANGE[0], max=CHROMA_DENOISE_RANGE[1], widget=Widget.slider, description="Chroma denoise")


class IrLightSettings(BaseSettings):
    """The device's two IR lights, which the mono sensors see."""
    dot_projector:  Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, widget=Widget.slider, description="IR dot projector brightness", block=True)
    flood_light:    Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, widget=Widget.slider, description="IR flood light brightness")
