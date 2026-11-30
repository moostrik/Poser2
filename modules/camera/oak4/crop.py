"""The part of a frame a player's pose is made on, and how the device's Scripts pack it into a message."""

import struct
from dataclasses import dataclass

CROP_FORMAT: str = '<i4f'               # a `Crop`'s fields


@dataclass(frozen=True)
class Crop:
    """One player's crop: its id, and its center and size, normalized to the frame."""
    track_id: int
    x: float
    y: float
    width: float
    height: float


def unpack_crops(data: bytes) -> list[Crop]:
    """The crops of a frame as the crop Script packed them."""
    return [Crop(*values) for values in struct.iter_unpack(CROP_FORMAT, data)]
