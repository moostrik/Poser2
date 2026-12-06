"""The OAK sensors' settings the same on both OAKs: a color sensor's white balance and image, and the device's IR
lights; the mains flicker auto exposure avoids, and the ranges of the controls. Pure data; `ColorControl` and
`IrLightControl` write them to the device, each OAK's exposure control its exposure settings."""

from enum import IntEnum

from modules.settings import BaseSettings, Field, Widget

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


class ColorSettings(BaseSettings):
    """A color sensor's white balance and image controls, in the order they are sent; `balance` is the user's manual
    value, `balance_used` what the sensor uses now."""
    auto_balance:   Field[bool] = Field(True, block=True, description="Auto white balance")
    auto_balance_lock: Field[bool] = Field(False, description="Hold auto white balance where it is now")
    balance:        Field[int]  = Field(BALANCE_RANGE[0], min=BALANCE_RANGE[0], max=BALANCE_RANGE[1], widget=Widget.slider, description="White balance (K)")
    balance_used:   Field[int]  = Field(0, access=Field.DISPLAY, saved=False, description="White balance the sensor uses now (K)")
    brightness:     Field[int]  = Field(0, min=BRIGHTNESS_RANGE[0], max=BRIGHTNESS_RANGE[1], widget=Widget.slider, block=True, description="Brightness")
    contrast:       Field[int]  = Field(0, min=CONTRAST_RANGE[0], max=CONTRAST_RANGE[1], widget=Widget.slider, description="Contrast")
    saturation:     Field[int]  = Field(0, min=SATURATION_RANGE[0], max=SATURATION_RANGE[1], widget=Widget.slider, description="Saturation")
    luma_denoise:   Field[int]  = Field(0, min=LUMA_DENOISE_RANGE[0], max=LUMA_DENOISE_RANGE[1], widget=Widget.slider, description="Luma denoise")
    chroma_denoise: Field[int]  = Field(0, min=CHROMA_DENOISE_RANGE[0], max=CHROMA_DENOISE_RANGE[1], widget=Widget.slider, description="Chroma denoise")
    sharpness:      Field[int]  = Field(0, min=SHARPNESS_RANGE[0], max=SHARPNESS_RANGE[1], widget=Widget.slider, description="Sharpness")


class IrLightSettings(BaseSettings):
    """The device's two IR lights, which the mono sensors see."""
    dot_projector:  Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, widget=Widget.slider, description="IR dot projector brightness", block=True)
    flood_light:    Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, widget=Widget.slider, description="IR flood light brightness")
