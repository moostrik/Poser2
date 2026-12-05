"""The pose pipeline's settings."""

from modules.settings import BaseSettings, Field, Pinned


class PosePipelineSettings(BaseSettings):
    """The pipeline's monitors."""
    avg_fps:      Field[int]   = Field(0, access=Field.DISPLAY, label="Pose sets", description="Pose sets the frame stages hand on, average (fps)")
    pose_fps:     Field[int]   = Field(0, access=Field.DISPLAY, label="Poses", description="Pose sets with points, average (fps)")
    latency:      Field[float] = Field(float('nan'), access=Field.DISPLAY, pinned=Pinned.MAIN, label="Poses",
                                       description="Frame capture to the last frame stage's poses, average (ms)")
