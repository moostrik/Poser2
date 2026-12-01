"""The pose pipeline's settings."""

from modules.settings import BaseSettings, Field, Pinned


class PosePipelineSettings(BaseSettings):
    """The pipeline's monitors."""
    avg_fps:      Field[int]   = Field(0, access=Field.READ, label="Pose sets", description="Pose sets the frame stages hand on: average / 1% low (fps)")
    low_fps:      Field[int]   = Field(0, access=Field.READ, joined=True, description="Pose sets the frame stages hand on, 1% low (fps)")
    pose_fps:     Field[int]   = Field(0, access=Field.READ, label="Poses", description="Pose sets with points: average / 1% low (fps)")
    pose_low_fps: Field[int]   = Field(0, access=Field.READ, joined=True, description="Pose sets with points, 1% low (fps)")
    latency:      Field[int]   = Field(0, access=Field.READ, pinned=Pinned.LATENCY, label="Poses",
                                       description="Frame capture to the last frame stage's poses: average / 99th percentile (ms)")
    latency_p99:  Field[int]   = Field(0, access=Field.READ, joined=True,
                                       description="Frame capture to the last frame stage's poses, 99th percentile (ms)")
