"""The cameras' health: what they report about themselves against what the settings file says they should be."""

import logging
import math
from collections.abc import Sequence

from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import Verdict

from .geometry import TILT_STEP, correction_roll, wrapped_angle
from .settings import RigCameraSettings

logger = logging.getLogger(__name__)

# The fraction a camera's measured frame rate may drift from its configured `fps` before it warns.
FPS_TOLERANCE: float = 0.05
# How long (s) a camera may give no frame, and how long after the first update it is not judged yet.
MAX_AGE: float = 1.0
START_TIME: float = 10.0


class CameraHealthSettings(BaseSettings):
    """The pinned verdict on the cameras, with the rate it shows, and the verdicts it is made of."""
    avg_fps:         Field[int]      = Field(0, access=Field.READ, label="Slowest camera", description="The slowest camera's average video rate (fps)")
    camera:          Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, pinned=Pinned.MAIN, widget=Widget.status, options=avg_fps,
                                          description="The slowest camera's average rate (fps); the log names the camera that is off")
    mount:           Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, widget=Widget.status,
                                          description=f"Each camera's tilt and roll within {TILT_STEP:g}° of its correction; Straighten fixes one off")
    camera_fps:      Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, widget=Widget.status,
                                          description=f"Camera frame rates within {FPS_TOLERANCE:.0%} of fps, a frame within {MAX_AGE:g} s; each camera view shows its rate")


def mount_deviation(camera: RigCameraSettings) -> tuple[float, float]:
    """The camera's signed (tilt, roll) deviation (°): the measured tilt and roll less what the straight image is
    corrected for, the roll past the rotation; NaN without a reading or a correction."""
    readings = camera.readings
    roll: float = (math.nan if math.isnan(readings.roll_measured) or math.isnan(readings.roll_corrected)
                   else wrapped_angle(correction_roll(readings.roll_measured, int(camera.rotation)) - readings.roll_corrected))
    return (readings.tilt_measured - readings.tilt_corrected, roll)


def fps_deviation(camera: RigCameraSettings) -> float:
    """The camera's signed frame-rate deviation as a fraction of its configured `fps`."""
    return camera.readings.video_fps / camera.fps - 1.0


def mount_off(camera: RigCameraSettings) -> bool:
    """Whether the camera's tilt or roll is off its correction; not without a reading."""
    return any(abs(value) > TILT_STEP for value in mount_deviation(camera))     # NaN is off nothing


def without_frames(camera: RigCameraSettings) -> bool:
    """Whether the camera gave no frame for `MAX_AGE`, or none at all."""
    return not camera.readings.video_age < MAX_AGE


class CameraHealth:
    """The cameras' readings as the panel's verdicts: mounted as expected, at their rate. Judged from `START_TIME` after
    the first update, as a camera takes seconds to open."""

    def __init__(self, cameras: Sequence[RigCameraSettings], settings: CameraHealthSettings) -> None:
        self._cameras: Sequence[RigCameraSettings] = cameras
        self.settings: CameraHealthSettings = settings
        self._started: float | None = None

    def _off(self, camera: RigCameraSettings) -> list[str]:
        """The checks this camera fails, as the log names them."""
        readings = camera.readings
        checks: list[str] = []
        if mount_off(camera):
            tilt, roll = mount_deviation(camera)
            checks.append(f"mount {tilt:+.2f}° tilt, {roll:+.2f}° roll off its correction")
        if without_frames(camera):
            checks.append(f"no frame for {MAX_AGE:g} s")
        elif abs(fps_deviation(camera)) > FPS_TOLERANCE:
            checks.append(f"rate {readings.video_fps:.1f} fps of {camera.fps:g}")
        return checks

    def _rate_verdict(self) -> Verdict:
        """The cameras' rates: red without a frame, amber off `fps`."""
        if any(map(without_frames, self._cameras)):
            return Verdict.RED
        return Verdict.AMBER if any(abs(fps_deviation(camera)) > FPS_TOLERANCE for camera in self._cameras) else Verdict.GREEN

    def update(self, now: float) -> None:
        """The rate shown and the two verdicts (`mount`, `camera_fps`), and the worse of them as the cameras' (`camera`),
        from their readings; as that turns worse, one line in the log with each camera and the checks it fails. Cheap;
        call it on the render tick, at its time `now` (s)."""
        s = self.settings
        s.avg_fps = round(min((camera.readings.video_fps for camera in self._cameras), default=0.0))
        if self._started is None:
            self._started = now
        if now - self._started < START_TIME:
            return
        s.mount = Verdict.AMBER if any(map(mount_off, self._cameras)) else Verdict.GREEN
        s.camera_fps = self._rate_verdict()
        verdict: Verdict = max(s.mount, s.camera_fps)
        if verdict > max(s.camera, Verdict.GREEN):
            logger.warning("Camera health: %s", '; '.join(f"camera {index}: {', '.join(checks)}" for index, checks in
                                                          enumerate(map(self._off, self._cameras)) if checks))
        s.camera = verdict
