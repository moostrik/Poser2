"""The pose pipeline builder: an app declares its stages as a ``PipelineSpec``, ``PosePipeline`` builds them."""

from .spec import Domain, FrameSource, TickSource, PoseStep, GroupStep, Step, Merge, StageInput, StageSpec, PipelineSpec
from .settings import PosePipelineSettings
from .pose_pipeline import PosePipeline
