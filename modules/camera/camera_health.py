"""The cameras' health: what they report about themselves against what the settings file says they should be."""

import logging
import math
from collections.abc import Sequence

from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import DropWarning

from .geometry import TILT_STEP, correction_roll, wrapped_angle
from .settings import RigCameraSettings

logger = logging.getLogger(__name__)

# The fraction a camera's measured frame rate may drift from its configured `fps` before it warns.
FPS_TOLERANCE: float = 0.05


class CameraHealthSettings(BaseSettings):
    """The pinned verdict on the cameras, the verdicts it is made of, on their mount and rate, and the worst of their
    readings."""
    camera:          Field[bool]  = Field(False, access=Field.READ, pinned=Pinned.MAIN, widget=Widget.status,
                                          description="Every camera at its rate, without stutter, its mount as corrected; the log names the one off")
    mount:           Field[bool]  = Field(True, access=Field.READ, widget=Widget.status,
                                          description=f"Each camera's tilt and roll within {TILT_STEP:g}° of its correction; Straighten fixes one off")
    camera_fps:      Field[bool]  = Field(False, access=Field.READ, widget=Widget.status,
                                          description=f"Camera frame rates within {FPS_TOLERANCE:.0%} of fps; each camera view shows its rate")
    video_rate:      Field[bool]  = Field(False, access=Field.READ, widget=Widget.status, label="Video",
                                          description="Every camera's 1% low video rate at least half its fps")
    video_fps_avg:   Field[int]   = Field(0, access=Field.READ, label="Video",
                                          description="Slowest camera's video rate: average / 1% low (fps)")
    video_low_fps:   Field[int]   = Field(0, access=Field.READ, joined=True,
                                          description="Slowest camera's video rate, 1% low (fps)")
    video_latency:   Field[int]   = Field(0, access=Field.READ, pinned=Pinned.LATENCY, label="Video",
                                          description="Frame capture to arrival on the PC, the worst camera: average / 99th percentile (ms)")
    video_latency_p99: Field[int] = Field(0, access=Field.READ, joined=True,
                                          description="Frame capture to arrival on the PC, the worst camera's 99th percentile (ms)")
    depth_latency:   Field[int]   = Field(0, access=Field.READ, label="Depth",
                                          description="Frame capture to the depth's arrival on the PC, the worst camera: average / 99th percentile (ms)")
    depth_latency_p99: Field[int] = Field(0, access=Field.READ, joined=True,
                                          description="Frame capture to the depth's arrival on the PC, the worst camera's 99th percentile (ms)")
    link:            Field[str]   = Field("", access=Field.READ, label="Link", description="How the cameras reach the PC")

# The fraction of its configured `fps` a camera's 1% low video rate may dip to before it warns
# (delivery stutter, which the average hides).
LOW_RATE_FACTOR: float = 0.5

# A rig camera's drop counts, each since the start
DROP_READINGS: tuple[str, ...] = ('dropped_tracklets', 'dropped_crops', 'dropped_depth','dropped_clips')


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


class CameraHealth:
    """The cameras' readings as the panel's verdicts: mounted as expected, at their rate, without stutter; and their
    drop counts (`DROP_READINGS`) warned of as a stage's are (`utils.DropWarning`), the rise on each tick."""

    def __init__(self, cameras: Sequence[RigCameraSettings], settings: CameraHealthSettings) -> None:
        self._cameras: Sequence[RigCameraSettings] = cameras
        self.settings: CameraHealthSettings = settings
        self._drop_warnings: list[dict[str, DropWarning]] = [
            {reading: DropWarning(f"Camera {index} {reading}") for reading in DROP_READINGS} for index in range(len(cameras))]
        self._drops_seen: list[dict[str, int]] = [{reading: 0 for reading in DROP_READINGS} for _ in cameras]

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
        ok: bool = s.mount and s.camera_fps and s.video_rate
        if s.camera and not ok:
            logger.warning("Camera health: %s", '; '.join(f"camera {index}: {', '.join(checks)}" for index, checks in
                                                          enumerate(map(self._off, self._cameras)) if checks))
        s.camera = ok

    def update(self, now: float) -> None:
        """Recompute the three verdicts (`mount`, `camera_fps`, `video_rate`), the one they make (`camera`) and the worst
        readings, and warn of the drop counts' rise. Cheap; call it on the render tick, whose time (`now`, s) paces the warnings."""
        self._warn_drops(now)
        mount_deviations: list[float] = [abs(value) for camera in self._cameras
                                         for value in mount_deviation(camera) if not math.isnan(value)]
        self.settings.mount = all(value <= TILT_STEP for value in mount_deviations)
        self.settings.camera_fps = all(abs(fps_deviation(camera)) <= FPS_TOLERANCE for camera in self._cameras)
        lows: list[float] = [camera.readings.video_low_fps for camera in self._cameras]
        self.settings.video_fps_avg = round(min((camera.readings.video_fps for camera in self._cameras), default=0.0))
        self.settings.video_low_fps = round(min(lows, default=0.0))
        self.settings.video_rate = all(low >= LOW_RATE_FACTOR * camera.fps for camera, low in zip(self._cameras, lows))
        self.settings.video_latency = round(max((camera.readings.video_latency for camera in self._cameras), default=0.0))
        self.settings.video_latency_p99 = round(max((camera.readings.video_latency_p99 for camera in self._cameras), default=0.0))
        self.settings.depth_latency = round(max((camera.readings.depth_latency for camera in self._cameras), default=0.0))
        self.settings.depth_latency_p99 = round(max((camera.readings.depth_latency_p99 for camera in self._cameras), default=0.0))
        self._judge()
        self.settings.link = ', '.join(sorted({camera.readings.link for camera in self._cameras if camera.readings.link}))

    def _warn_drops(self, now: float) -> None:
        """Each camera's drop counts' rise since the last tick, warned of at most once a second with its sum."""
        for camera, seen, warnings in zip(self._cameras, self._drops_seen, self._drop_warnings):
            for reading in DROP_READINGS:
                count: int = getattr(camera.readings, reading)
                warnings[reading].add(count - seen[reading])
                seen[reading] = count
                warnings[reading].warn(now)
