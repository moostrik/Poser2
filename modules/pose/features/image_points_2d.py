from enum import IntEnum

import numpy as np

from .base.base_vector_feature import BaseVectorFeature
from .points_2d import PointLandmark, Points2D
from modules.utils import Rect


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

    def to_box(self, box: Rect) -> Points2D:
        """The points counted in ``box`` (0 to 1 across it), the reverse of ``Points2D.to_image``; within
        ``Points2D``'s range, scores kept."""
        low, high = Points2D.range()
        with np.errstate(invalid='ignore'):
            values = (self._values - np.array([box.x, box.y])) / np.array([box.width, box.height])
        return Points2D(np.clip(values, low, high).astype(np.float32), self._scores.copy())
