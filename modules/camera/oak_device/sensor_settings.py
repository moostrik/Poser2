"""The OAK sensors' settings, the same on both OAKs: what every sensor has, what only a color sensor has, and the
device's IR lights; the ranges of their controls. Pure data; `SensorControl`, `ColorSensorControl` and
`IrLightControl` write them to the device."""

from enum import IntEnum

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Rect

# The control ranges in the `CameraControl` docs. Exposure and ISO are the OAK-D's sensors'; the OAK4's IMX586 has its
# own, measured (`oak4/sensor.py`).
EXPOSURE_RANGE:       tuple[int, int] = (1000, 33000)
ISO_RANGE:            tuple[int, int] = ( 100, 1600 )
BALANCE_RANGE:        tuple[int, int] = (1000, 12000)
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
    AUTO = 3


class SensorSettings(BaseSettings):
    """What every sensor has: its exposure, ISO and auto exposure, and what auto exposure works within."""
    exposure:       Field[int]  = Field(EXPOSURE_RANGE[0], min=EXPOSURE_RANGE[0], max=EXPOSURE_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="Exposure (µs)", newline=True)
    iso:            Field[int]  = Field(ISO_RANGE[0], min=ISO_RANGE[0], max=ISO_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="ISO")
    auto_exposure:  Field[bool] = Field(True, widget=Widget.switch, description="Auto exposure")
    auto_exposure_lock: Field[bool] = Field(False, widget=Widget.switch, description="Hold auto exposure where it is now")
    exposure_compensation: Field[int] = Field(0, min=COMPENSATION_RANGE[0], max=COMPENSATION_RANGE[1], widget=Widget.slider, description="Auto exposure target, darker or brighter", newline=True)
    anti_banding:   Field[AntiBanding] = Field(AntiBanding.MAINS_50_HZ, description="Mains flicker auto exposure avoids")
    exposure_region: Field[Rect] = Field(Rect(0.0, 0.0, 1.0, 1.0), newline=True, description="Part of the delivered frame auto exposure measures, in fractions of it")


class ColorSensorSettings(BaseSettings):
    """What only a color sensor has: its white balance and its image controls."""
    balance:        Field[int]  = Field(BALANCE_RANGE[0], min=BALANCE_RANGE[0], max=BALANCE_RANGE[1], access=Field.READWRITE, widget=Widget.slider, description="White balance (K)", newline=True)
    auto_balance:   Field[bool] = Field(True, widget=Widget.switch, description="Auto white balance")
    auto_balance_lock: Field[bool] = Field(False, widget=Widget.switch, description="Hold auto white balance where it is now")
    brightness:     Field[int]  = Field(0, min=BRIGHTNESS_RANGE[0], max=BRIGHTNESS_RANGE[1], widget=Widget.slider, description="Brightness", newline=True)
    contrast:       Field[int]  = Field(0, min=CONTRAST_RANGE[0], max=CONTRAST_RANGE[1], widget=Widget.slider, description="Contrast")
    saturation:     Field[int]  = Field(0, min=SATURATION_RANGE[0], max=SATURATION_RANGE[1], widget=Widget.slider, description="Saturation")
    denoise:        Field[int]  = Field(0, min=LUMA_DENOISE_RANGE[0], max=LUMA_DENOISE_RANGE[1], widget=Widget.slider, description="Luma denoise")
    chroma_denoise: Field[int]  = Field(0, min=CHROMA_DENOISE_RANGE[0], max=CHROMA_DENOISE_RANGE[1], widget=Widget.slider, description="Chroma denoise")
    sharpness:      Field[int]  = Field(0, min=SHARPNESS_RANGE[0], max=SHARPNESS_RANGE[1], widget=Widget.slider, description="Sharpness")


class IrLightSettings(BaseSettings):
    """The device's two IR lights, which the mono sensors see."""
    dot_projector:  Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, widget=Widget.slider, description="IR dot projector brightness", newline=True)
    flood_light:    Field[float] = Field(0.0, min=0.0, max=1.0, step=0.05, widget=Widget.slider, description="IR flood light brightness")


def set_fields(settings: BaseSettings) -> list[str]:
    """The fields of `settings` a person set away from their defaults; a read-back (`READWRITE`) is never counted."""
    return [name for name, field in settings.fields.items()
            if field.access is Field.WRITE and field.widget != Widget.button and getattr(settings, name) != field.default]


def require_defaults(settings: BaseSettings, group: str, reason: str, camera: str) -> None:
    """Refuses, with an error that names them, the fields of `group` a person set where they have no stage."""
    names: list[str] = set_fields(settings)
    if names:
        raise ValueError(f'{camera}: {group} {", ".join(names)} set {reason}; set them back to their defaults')
