"""The cameras' health: what they report about themselves against what the settings file says they should be."""

import math
from collections.abc import Sequence

from modules.settings import BaseSettings, Field, Widget
from modules.utils import DropWarning

from .geometry import TILT_STEP, correction_roll, wrapped_angle
from .settings import RigCameraSettings

# The fraction a camera's measured frame rate may drift from its configured `fps` before it warns.
FPS_TOLERANCE: float = 0.05


class CameraHealthSettings(BaseSettings):
    """The pinned verdicts on the cameras' mount and rate, and the worst of their readings."""
    mount:           Field[bool]  = Field(True, access=Field.READ, pinned=True, widget=Widget.status,
                                          description=f"Each camera's tilt and roll within {TILT_STEP:g}° of its correction; Straighten fixes one off")
    camera_fps:      Field[bool]  = Field(False, access=Field.READ, pinned=True, widget=Widget.status,
                                          description=f"Camera frame rates within {FPS_TOLERANCE:.0%} of fps; each camera view shows its rate")
    video_rate:      Field[bool]  = Field(False, access=Field.READ, pinned=True, widget=Widget.status, label="Video",
                                          description="Every camera's momentary video rate above half its fps")
    video_fps_avg:   Field[float] = Field(0.0, access=Field.READ, pinned=True, label="Video", unit="fps",
                                          description="Slowest camera's average video rate")
    video_min_fps:   Field[float] = Field(0.0, access=Field.READ, pinned=True, label="Video min", unit="fps",
                                          description="Worst momentary video rate across the cameras")
    video_latency:   Field[float] = Field(0.0, access=Field.READ, pinned=True, label="Video latency", unit="ms",
                                          description="Slowest camera's frame capture to arrival on the PC")
    depth_latency:   Field[float] = Field(0.0, access=Field.READ, pinned=True, label="Depth latency", unit="ms",
                                          description="Slowest camera's depth capture to arrival on the PC")
    link:            Field[str]   = Field("", access=Field.READ, pinned=True, label="Link", description="How the cameras reach the PC")

# The fraction of its configured `fps` a camera's momentary video rate may dip to before it warns
# (delivery stutter: one late frame is a dip in the momentary rate the average hides).
MIN_RATE_FACTOR: float = 0.5

# A rig camera's drop counts, each since the start
DROP_READINGS: tuple[str, ...] = ('dropped_tracklets', 'dropped_depth', 'dropped_clips')


def mount_deviation(camera: RigCameraSettings) -> tuple[float, float]:
    """The camera's signed (tilt, roll) deviation (°): the measured tilt and roll less what the straight image is
    corrected for, the roll past the mount; NaN without a reading or a correction."""
    readings = camera.readings
    roll: float = (math.nan if math.isnan(readings.roll_measured) or math.isnan(readings.roll_corrected)
                   else wrapped_angle(correction_roll(readings.roll_measured, camera.mount) - readings.roll_corrected))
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

    def update(self, now: float) -> None:
        """Recompute the three verdicts (`mount`, `camera_fps`, `video_rate`) and the worst readings, and warn of the
        drop counts' rise. Cheap; call it on the render tick, whose time (`now`, s) paces the warnings."""
        self._warn_drops(now)
        mount_deviations: list[float] = [abs(value) for camera in self._cameras
                                         for value in mount_deviation(camera) if not math.isnan(value)]
        self.settings.mount = all(value <= TILT_STEP for value in mount_deviations)
        self.settings.camera_fps = all(abs(fps_deviation(camera)) <= FPS_TOLERANCE for camera in self._cameras)
        minimums: list[float] = [camera.readings.video_min_fps for camera in self._cameras]
        self.settings.video_fps_avg = min((camera.readings.video_fps for camera in self._cameras), default=0.0)
        self.settings.video_min_fps = min(minimums, default=0.0)
        self.settings.video_rate = all(minimum >= MIN_RATE_FACTOR * camera.fps
                                        for camera, minimum in zip(self._cameras, minimums))
        self.settings.video_latency = max((camera.readings.video_latency for camera in self._cameras), default=0.0)
        self.settings.depth_latency = max((camera.readings.depth_latency for camera in self._cameras), default=0.0)
        self.settings.link = ', '.join(sorted({camera.readings.link for camera in self._cameras if camera.readings.link}))

    def _warn_drops(self, now: float) -> None:
        """Each camera's drop counts' rise since the last tick, warned of at most once a second with its sum."""
        for camera, seen, warnings in zip(self._cameras, self._drops_seen, self._drop_warnings):
            for reading in DROP_READINGS:
                count: int = getattr(camera.readings, reading)
                warnings[reading].add(count - seen[reading])
                seen[reading] = count
                warnings[reading].warn(now)
