"""The face detector's settings: the detection threshold, the pitch zero the head pose is measured from, and its run."""

from modules.settings import BaseSettings, Field, Group

from ..runner import RunnerSettings


class FaceDetectorSettings(BaseSettings):
    """The face detector's settings (SCRFD and the landmarks): its threshold, the head pose's pitch zero and its run."""

    threshold:   Field[float] = Field(0.5, min=0.1, max=1.0, step=0.05, description="Minimum detector score of a face")
    pitch_zero:  Field[float] = Field(0.48, min=0.3, max=0.7, step=0.01, description="Nose position between eyes (0) and mouth (1) that reads as pitch 0")
    runner:      Group[RunnerSettings] = Group(RunnerSettings, description="The detector's run")
