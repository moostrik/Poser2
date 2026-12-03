"""The cameras' health: what they report about themselves against what the settings file says they should be."""

import logging
import math
from collections.abc import Sequence

from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import START_TIME, Verdict

from .geometry import TILT_STEP, correction_roll, wrapped_angle
from .settings import DepthReadings, RigCameraSettings

logger = logging.getLogger(__name__)

# The fraction a camera's measured frame rate, and the rate of a track the app plays, may drift from its configured
# `fps` before it warns.
FPS_TOLERANCE: float = 0.05


class CameraHealthSettings(BaseSettings):
    """The pinned verdict on the cameras, and the mount verdict it holds besides their rates."""
    camera:          Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, pinned=Pinned.MAIN, widget=Widget.status,
                                          description=f"Each camera running, its tracks within {FPS_TOLERANCE:.0%} of fps, and its mount; the log names the camera that is off")
    mount:           Field[Verdict]  = Field(Verdict.GREY, access=Field.READ, widget=Widget.status,
                                          description=f"Each camera's tilt and roll within {TILT_STEP:g}° of its correction; Straighten fixes one off")


def mount_deviation(camera: RigCameraSettings) -> tuple[float, float]:
    """The camera's signed (tilt, roll) deviation (°): the measured tilt and roll less what the straight image is
    corrected for, the roll past the rotation; NaN without a reading or a correction."""
    readings = camera.readings
    roll: float = (math.nan if math.isnan(readings.roll_measured) or math.isnan(readings.roll_corrected)
                   else wrapped_angle(correction_roll(readings.roll_measured, int(camera.rotation)) - readings.roll_corrected))
    return (readings.tilt_measured - readings.tilt_corrected, roll)


def fps_deviation(camera: RigCameraSettings, rate: float | None = None) -> float:
    """A rate's signed deviation from the camera's configured `fps`, as a fraction of it: the video's, or `rate`."""
    return (camera.readings.video_fps if rate is None else rate) / camera.fps - 1.0


def mount_off(camera: RigCameraSettings) -> bool:
    """Whether the camera's tilt or roll is off its correction; not without a reading."""
    return any(abs(value) > TILT_STEP for value in mount_deviation(camera))     # NaN is off nothing


def track_rates(camera: RigCameraSettings, depth: bool, tracklets: bool, poses: bool, players: bool) -> dict[str, float]:
    """The rate of each track asked for, by its name: the video's always, the depth's, the tracklets', the poses', and
    the players', which come with the tracklets; 0 for depth on a camera whose readings hold none."""
    readings = camera.readings
    rates: dict[str, float] = {'video': readings.video_fps}
    if depth:
        rates['depth'] = readings.depth_fps if isinstance(readings, DepthReadings) else 0.0
    if tracklets:
        rates['tracklets'] = readings.tracker_fps
    if poses:
        rates['poses'] = readings.poses_fps
    if players:
        rates['players'] = readings.tracker_fps
    return rates


class CameraHealth:
    """The cameras' readings as the panel's verdicts: running, each track the app plays at the camera's rate, and
    mounted as expected. Judged from `START_TIME` after the first update, as a camera takes seconds to open."""

    def __init__(self, cameras: Sequence[RigCameraSettings], settings: CameraHealthSettings, depth: bool = False,
                 tracklets: bool = False, poses: bool = False, players: bool = False) -> None:
        """`depth`, `tracklets`, `poses`, `players`: the tracks the app plays besides the video, each a camera's to
        deliver."""
        self._cameras: Sequence[RigCameraSettings] = cameras
        self.settings: CameraHealthSettings = settings
        self._tracks: tuple[bool, bool, bool, bool] = (depth, tracklets, poses, players)
        self._started: float | None = None

    def _off_rate(self, camera: RigCameraSettings) -> dict[str, float]:
        """The tracks of this camera whose rate is off its `fps`, with their rates."""
        return {name: rate for name, rate in track_rates(camera, *self._tracks).items()
                if abs(fps_deviation(camera, rate)) > FPS_TOLERANCE}

    def _off(self, camera: RigCameraSettings) -> list[str]:
        """The checks this camera fails, as the log names them."""
        if not camera.readings.running:
            return ["not running"]
        checks: list[str] = [f"{name} {rate:.1f} fps of {camera.fps:g}" for name, rate in self._off_rate(camera).items()]
        if mount_off(camera):
            tilt, roll = mount_deviation(camera)
            checks.append(f"mount {tilt:+.2f}° tilt, {roll:+.2f}° roll off its correction")
        return checks

    def _rate_verdict(self) -> Verdict:
        """The cameras and their tracks: red for one that does not run, amber for a track off `fps`."""
        if not all(camera.readings.running for camera in self._cameras):
            return Verdict.RED
        return Verdict.AMBER if any(map(self._off_rate, self._cameras)) else Verdict.GREEN

    def update(self, now: float) -> None:
        """The mount verdict, and the worse of it and the rates' as the cameras' (`camera`), from their readings; as that
        turns worse, one line in the log with each camera and the checks it fails. Cheap; call it on the render tick, at
        its time `now` (s)."""
        s = self.settings
        if self._started is None:
            self._started = now
        if now - self._started < START_TIME:
            return
        s.mount = Verdict.AMBER if any(map(mount_off, self._cameras)) else Verdict.GREEN
        verdict: Verdict = max(s.mount, self._rate_verdict())
        if verdict > max(s.camera, Verdict.GREEN):
            logger.warning("Camera health: %s", '; '.join(f"camera {index}: {', '.join(checks)}" for index, checks in
                                                          enumerate(map(self._off, self._cameras)) if checks))
        s.camera = verdict
