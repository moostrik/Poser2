"""The cameras' health: what they report about themselves against what the settings file says they should be."""

import logging
import math
from collections.abc import Sequence
from typing import Protocol

from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import START_TIME, Verdict

from .geometry import TILT_STEP, correction_roll, wrapped_angle
from .settings import DepthReadings, RigCameraReadings, RigCameraSettings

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


class HasMountDeviation(Protocol):
    """A camera that answers how far its mount is off what it corrects for."""
    def mount_deviation(self) -> tuple[float, float]:
        """The signed (tilt, roll) deviation (°) of the measured mount from the correction; NaN without either."""
        ...


def mount_deviation(readings: RigCameraReadings, rotation: float, tilt: float, roll: float) -> tuple[float, float]:
    """The signed (tilt, roll) deviation (°) of the measured tilt and roll from a correction for `tilt` and `roll`, the
    roll past `rotation`; NaN without a reading or a correction."""
    roll_off: float = (math.nan if math.isnan(readings.roll_measured) or math.isnan(roll)
                       else wrapped_angle(correction_roll(readings.roll_measured, rotation) - roll))
    return (readings.tilt_measured - tilt, roll_off)


def fps_deviation(camera: RigCameraSettings, rate: float | None = None) -> float:
    """A rate's signed deviation from the camera's configured `fps`, as a fraction of it: the video's, or `rate`."""
    return (camera.readings.video_fps if rate is None else rate) / camera.fps - 1.0


def mount_off(deviation: tuple[float, float]) -> bool:
    """Whether a (tilt, roll) deviation is past `TILT_STEP`; not without a reading."""
    return any(abs(value) > TILT_STEP for value in deviation)     # NaN is off nothing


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

    def __init__(self, cameras: Sequence[RigCameraSettings], sources: Sequence[HasMountDeviation],
                 settings: CameraHealthSettings, depth: bool = False, tracklets: bool = False, poses: bool = False,
                 players: bool = False) -> None:
        """`sources`: the cameras that run, in the order of `cameras`, each asked its mount deviation; `depth`,
        `tracklets`, `poses`, `players`: the tracks the app plays besides the video, each a camera's to deliver."""
        self._cameras: Sequence[RigCameraSettings] = cameras
        self._sources: Sequence[HasMountDeviation] = sources
        self.settings: CameraHealthSettings = settings
        self._tracks: tuple[bool, bool, bool, bool] = (depth, tracklets, poses, players)
        self._started: float | None = None

    def _off_rate(self, camera: RigCameraSettings) -> dict[str, float]:
        """The tracks of this camera whose rate is off its `fps`, with their rates."""
        return {name: rate for name, rate in track_rates(camera, *self._tracks).items()
                if abs(fps_deviation(camera, rate)) > FPS_TOLERANCE}

    def _mount_deviation(self, index: int) -> tuple[float, float]:
        """The mount deviation of camera `index`; NaN for one without a source."""
        return self._sources[index].mount_deviation() if index < len(self._sources) else (math.nan, math.nan)

    def _off(self, index: int, camera: RigCameraSettings) -> list[str]:
        """The checks this camera fails, as the log names them."""
        if not camera.readings.running:
            return ["not running"]
        checks: list[str] = [f"{name} {rate:.1f} fps of {camera.fps:g}" for name, rate in self._off_rate(camera).items()]
        deviation: tuple[float, float] = self._mount_deviation(index)
        if mount_off(deviation):
            tilt, roll = deviation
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
        s.mount = (Verdict.AMBER if any(mount_off(self._mount_deviation(index)) for index in range(len(self._cameras)))
                   else Verdict.GREEN)
        verdict: Verdict = max(s.mount, self._rate_verdict())
        if verdict > max(s.camera, Verdict.GREEN):
            logger.warning("Camera health: %s", '; '.join(f"camera {index}: {', '.join(checks)}" for index, checks in
                                                          enumerate(map(self._off, range(len(self._cameras)), self._cameras)) if checks))
        s.camera = verdict
