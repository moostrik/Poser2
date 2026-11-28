import numpy as np

from ..nodes import FilterNode
from .._utils.angle_utils import AngleUtils
from .angle_extractor import AngleExtractorSettings
from ...features import AngleVelocity, BBox, BBoxElement, ImagePointVelocity2D, Points2D
from ...frame import Frame, replace


class AngleVelocityFromPointsExtractor(FilterNode):
    """The angular velocity (rad/s) of each angle from the points and their velocity, by the chain rule: no
    difference between frames. The points' velocity in the image is counted in the pose's box (divided by its
    width and height), so a box that shifts or resizes evenly turns no angle. An angle with a missing point,
    a missing velocity or no box is NaN with score 0.0.

    It reads the angle extractor's settings, so both count in the same aspect ratio."""

    def __init__(self, settings: AngleExtractorSettings | None = None) -> None:
        self.settings: AngleExtractorSettings = settings if settings is not None else AngleExtractorSettings()

    def process(self, pose: Frame) -> Frame:
        box = pose[BBox]
        size = np.array([box[BBoxElement.width], box[BBoxElement.height]], dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            in_box = pose[ImagePointVelocity2D].values / size             # NaN without a box
        velocity: AngleVelocity = AngleUtils.velocity_from_points(pose[Points2D], in_box, self.settings.aspect_ratio)
        return replace(pose, {AngleVelocity: velocity})
