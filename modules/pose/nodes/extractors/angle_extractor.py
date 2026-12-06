# Pose imports
from ...features import Angles, Points2D
from ..nodes import FilterNode
from .._utils.angle_utils import AngleUtils
from ...frame import Frame, replace


class AngleExtractor(FilterNode):
    """Computes joint angles from pose keypoint data.

    Calculates:
    - Joint angles: Angular measurements at body joints (shoulders, elbows, hips, knees)
    - Head yaw: Head rotation relative to torso

    Uses PoseAngleFactory to compute angles from 2D keypoint positions with proper
    rotation offsets and symmetric mirroring for right-side joints. ``aspect_ratio`` is the width over the height of
    the box the points are counted in: the pose model's input.
    """

    def __init__(self, aspect_ratio: float) -> None:
        self.aspect_ratio: float = aspect_ratio

    def process(self, pose: Frame) -> Frame:
        """Compute angles for all poses and emit enriched results."""
        angles: Angles = AngleUtils.from_points(pose[Points2D], aspect_ratio=self.aspect_ratio)
        return replace(pose, {Angles: angles})