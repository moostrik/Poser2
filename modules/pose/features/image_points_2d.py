from enum import IntEnum

from .base.base_vector_feature import BaseVectorFeature
from .points_2d import PointLandmark


class ImagePoints2D(BaseVectorFeature[PointLandmark]):
    """The body landmarks' positions in the coordinates of the image (0 to 1 across it), where ``Points2D``
    counts them in the pose's box."""

    @classmethod
    def enum(cls) -> type[IntEnum]:
        return PointLandmark

    @classmethod
    def range(cls) -> tuple[float, float]:
        return (-1.0, 2.0)

    @classmethod
    def display_range(cls) -> tuple[float, float]:
        return (0.0, 1.0)

    @classmethod
    def dimensions(cls) -> int:
        return 2
