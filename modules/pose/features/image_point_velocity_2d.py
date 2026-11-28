from enum import IntEnum

from .base.base_feature import UNBOUNDED_RANGE
from .base.base_vector_feature import BaseVectorFeature
from .points_2d import PointLandmark


class ImagePointVelocity2D(BaseVectorFeature[PointLandmark]):
    """The body landmarks' velocities in the image: image sizes per second, x and y."""

    @classmethod
    def enum(cls) -> type[IntEnum]:
        return PointLandmark

    @classmethod
    def range(cls) -> tuple[float, float]:
        return UNBOUNDED_RANGE

    @classmethod
    def display_range(cls) -> tuple[float, float]:
        return (-1.0, 1.0)

    @classmethod
    def dimensions(cls) -> int:
        return 2
