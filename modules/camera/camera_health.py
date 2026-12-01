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


class CameraHealthSettings(BaseSettings):
    """The pinned verdict on the cameras and the verdicts it is made of, on their mount and rate."""
    camera:          Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, pinned=Pinned.MAIN, widget=Widget.status,
                                          description="Every camera at its rate, without stutter, its mount as corrected; the log names the one off")
    mount:           Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, widget=Widget.status,
                                          description=f"Each camera's tilt and roll within {TILT_STEP:g}° of its correction; Straighten fixes one off")
    camera_fps:      Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, widget=Widget.status,
                                          description=f"Camera frame rates within {FPS_TOLERANCE:.0%} of fps; each camera view shows its rate")
    video_rate:      Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, widget=Widget.status, label="Video",
                                          description="Every camera's 1% low video rate at least half its fps")

# The fraction of its configured `fps` a camera's 1% low video rate may dip to before it warns
# (delivery stutter, which the average hides).
LOW_RATE_FACTOR: float = 0.5


def mount_deviation(camera: RigCameraSettings) -> tuple[float, float]:
    """The camera's signed (tilt, roll) deviation (°): the measured tilt and roll less what the straight image is
    corrected for, the roll past the rotation; NaN without a reading or a correction."""
    readings = camera.readings
    roll: float = (math.nan if math.isnan(readings.roll_measured) or math.isnan(readings.roll_corrected)
                   else wrapped_angle(correction_roll(readings.roll_measured, int(camera.rotation)) - readings.roll_corrected))
    return (readings.tilt_measured - readings.tilt_corrected, roll)


def _verdict(ok: bool) -> Verdict:
    return Verdict.GREEN if ok else Verdict.RED


def fps_deviation(camera: RigCameraSettings) -> float:
    """The camera's signed frame-rate deviation as a fraction of its configured `fps`."""
    return camera.readings.video_fps / camera.fps - 1.0


class CameraHealth:
    """The cameras' readings as the panel's verdicts: mounted as expected, at their rate, without stutter."""

    def __init__(self, cameras: Sequence[RigCameraSettings], settings: CameraHealthSettings) -> None:
        self._cameras: Sequence[RigCameraSettings] = cameras
        self.settings: CameraHealthSettings = settings

    def _off(self, camera: RigCameraSettings) -> list[str]:
        """The checks this camera fails, as the log names them."""
        readings = camera.readings
        checks: list[str] = []
        deviations: tuple[float, float] = mount_deviation(camera)
        if any(abs(value) > TILT_STEP for value in deviations if not math.isnan(value)):
            checks.append(f"mount {deviations[0]:+.2f}° tilt, {deviations[1]:+.2f}° roll off its correction")
        if abs(fps_deviation(camera)) > FPS_TOLERANCE:
            checks.append(f"rate {readings.video_fps:.1f} fps of {camera.fps:g}")
        if readings.video_low_fps < LOW_RATE_FACTOR * camera.fps:
            checks.append(f"1% low {readings.video_low_fps:.1f} fps of {camera.fps:g}")
        return checks

    def _judge(self) -> None:
        """The cameras' verdict; as it turns red, one line in the log with each camera and the checks it fails."""
        s = self.settings
        ok: bool = all(verdict == Verdict.GREEN for verdict in (s.mount, s.camera_fps, s.video_rate))
        if s.camera != Verdict.RED and not ok:
            logger.warning("Camera health: %s", '; '.join(f"camera {index}: {', '.join(checks)}" for index, checks in
                                                          enumerate(map(self._off, self._cameras)) if checks))
        s.camera = _verdict(ok)

    def update(self, now: float) -> None:
        """Recompute the three verdicts (`mount`, `camera_fps`, `video_rate`), and the one they make
        (`camera`), from their readings. Cheap; call it on the render tick, at its time `now` (s)."""
        mount_deviations: list[float] = [abs(value) for camera in self._cameras
                                         for value in mount_deviation(camera) if not math.isnan(value)]
        self.settings.mount = _verdict(all(value <= TILT_STEP for value in mount_deviations))
        self.settings.camera_fps = _verdict(all(abs(fps_deviation(camera)) <= FPS_TOLERANCE for camera in self._cameras))
        lows: list[float] = [camera.readings.video_low_fps for camera in self._cameras]
        self.settings.video_rate = _verdict(all(low >= LOW_RATE_FACTOR * camera.fps for camera, low in zip(self._cameras, lows)))
        self._judge()
