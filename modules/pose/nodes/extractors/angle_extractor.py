# Pose imports
from ...features import Angles, Points2D
from ..nodes import FilterNode
from .._utils.angle_utils import AngleUtils
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class AngleExtractorSettings(BaseSettings):
    """Configuration for AngleExtractor."""
    aspect_ratio: Field[float] = Field(0.75, access=Field.INIT, description="Width over height of the box the points are counted in")


class AngleExtractor(FilterNode):
    """Computes joint angles from pose keypoint data.

    Calculates:
    - Joint angles: Angular measurements at body joints (shoulders, elbows, hips, knees)
    - Head yaw: Head rotation relative to torso

    Uses PoseAngleFactory to compute angles from 2D keypoint positions with proper
    rotation offsets and symmetric mirroring for right-side joints.
    """

    def __init__(self, settings: AngleExtractorSettings | None = None) -> None:
        self.settings = settings if settings is not None else AngleExtractorSettings()

    def process(self, pose: Frame) -> Frame:
        """Compute angles for all poses and emit enriched results."""
        angles: Angles = AngleUtils.from_points(pose[Points2D], aspect_ratio=self.settings.aspect_ratio)
        return replace(pose, {Angles: angles})