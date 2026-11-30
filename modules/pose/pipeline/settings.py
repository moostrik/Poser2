"""The pose pipeline's settings."""

from modules.settings import BaseSettings, Field, Pinned, Widget


class PosePipelineSettings(BaseSettings):
    """The rate the pose sets are to come at, and the pipeline's monitors."""
    fps:          Field[float] = Field(30.0, access=Field.INIT, visible=False, description="The cameras' frame rate (fps)")
    interval:     Field[int]   = Field(1, min=1, max=8, visible=False, description="Frames from one pose crop to the next")
    avg_fps:      Field[int]   = Field(0, access=Field.READ, label="Pose sets", description="Pose sets the frame stages hand on: average / 1% low (fps)")
    low_fps:      Field[int]   = Field(0, access=Field.READ, joined=True, description="Pose sets the frame stages hand on, 1% low (fps)")
    target_fps:   Field[float] = Field(0.0, access=Field.READ, description="The rate pose sets are to come at: the cameras' over the crop interval (fps)")
    input:        Field[bool]  = Field(False, access=Field.READ, pinned=Pinned.MAIN, widget=Widget.status, options=avg_fps, target=target_fps,
                                       description="Pose sets: average / 1% low (fps), against the target")
    pose_fps:     Field[int]   = Field(0, access=Field.READ, label="Poses", description="Pose sets with points: average / 1% low (fps)")
    pose_low_fps: Field[int]   = Field(0, access=Field.READ, joined=True, description="Pose sets with points, 1% low (fps)")
    latency:      Field[int]   = Field(0, access=Field.READ, pinned=Pinned.LATENCY, label="Poses",
                                       description="Frame capture to the last frame stage's poses: average / 99th percentile (ms)")
    latency_p99:  Field[int]   = Field(0, access=Field.READ, joined=True,
                                       description="Frame capture to the last frame stage's poses, 99th percentile (ms)")
    dropped:      Field[int]   = Field(0, access=Field.READ, description="Pose sets dropped while the frame stages fell behind, handed on as missing")
