"""A camera fed from recordings without a device: the camera's tracks as a `CameraSource`. Its frames and its tracklets
are each played by a `TrackReplay` of their producer, the camera's codec and the tracklets' codec, which hands every
item out at its recorded latency after its capture, on the play's clock (`PlayClock`); this camera adds what a camera
delivers with them and plays nothing itself.

A frame goes on as the camera delivered it: the mirror as recorded, depth frames with the recorded alignment, and the
reprojection in the app's `projection` through its `rotation` (the recording keeps neither), with the app's
`tilt_correction` of the recorded tilt past its `view_tilt` and the recorded roll on the recorded lens, for a
chunk whose video was not straightened when delivered (`CameraTrackInfo.straightened`). It carries the recorded
readings and lens, so a recording played can be recorded again as it was. The device's warp is not applied here: a
replay plays what was recorded. Its parts write what the recording says of them, its video's and depth's rates and its
tilt and roll, into the groups it is given: a live camera's own in a rig app, a `ReplayCameraSettings` of its own in
smile. The recording is a part too: the player's verdict, amber when the recording lacks a track the app plays.

A recording that keeps the tracklets plays them, stamped with the frame's capture, marked `straightened`: they are in
the straight image, so nothing straightens them again. One that keeps the players a camera that picks its players held
hands them on with them, as recorded, their times on the play's clock: it runs nothing of the camera's. The frames and
the tracklets go out from their replays' threads, each producer's on its own, as live. It makes no data of its own.
"""

import logging
import math
import time
from dataclasses import replace
from typing import Protocol

from modules.recording import PlayerSettings, ReplayFeed, TrackReplay
from modules.utils import Broadcast, Verdict

from ..camera_status import CameraParts, CameraStatus
from ..frame import CameraFrame, FrameReadings, FrameType
from ..geometry import Reprojection, TiltCorrection, rotation_reprojection
from ..imu_readout import ImuReadout
from ..settings import ImuReadoutSettings, SourceSettings, StreamSettings
from ..source import CameraFrameCallback, CameraTrackletCallback
from ..stream_meter import StreamMeter
from ..track_codec import CameraTrackCodec, TrackletTrackCodec
from ..tracklet import CameraTracklets

logger = logging.getLogger(__name__)


class RecordingFeed(ReplayFeed, Protocol):
    """What a replay camera needs of a player (`Player`): its captures and jumps, and its settings, whose verdict says
    whether the recording holds the app's tracks."""
    settings: PlayerSettings


class RecordingPart:
    """The recording as a part of a replay camera: the player's verdict and reason, taken at each judgement."""
    def __init__(self, settings: PlayerSettings) -> None:
        self.settings: PlayerSettings = settings
        self.name: str = 'recording'
        self.health: Verdict = Verdict.GREY
        self.reason: str = ''

    def update(self) -> None:
        self.health = self.settings.health
        self.reason = self.settings.reason


class Camera:
    def __init__(self, player: RecordingFeed, codec: CameraTrackCodec, tracklet_codec: TrackletTrackCodec | None,
                 settings: SourceSettings, sensor: StreamSettings, imu: ImuReadoutSettings | None = None,
                 depth: StreamSettings | None = None, cam_id: int = 0, tilt_correction: TiltCorrection | None = None,
                 rotation: int = 0, requested_fps: float | None = None) -> None:
        """`codec`: the camera's tracks'; `tracklet_codec`: its tracklets', None for an app that plays none.
        `settings`, `sensor`, `imu`, `depth`: the groups its verdict, its video, its tilt and roll and its depth go
        into, None for a part it does not show; the lens comes with the recording. `tilt_correction`: the app
        camera's, its rotation and projection the app's; `rotation` the app's, for a chunk played without one.
        `requested_fps`: the rate its streams are judged against, None for none."""
        self.cam_id: int = cam_id
        self.settings: SourceSettings = settings
        self.requested_fps: float | None = requested_fps
        self.running: bool = False
        self.rotation: int = rotation                         # the app's: the recording keeps no rotation, nor projection
        self.tilt_correction: TiltCorrection | None = tilt_correction
        self.frames: TrackReplay = TrackReplay(player, codec, cam_id, 'Camera')
        self.tracklets: TrackReplay | None = (TrackReplay(player, tracklet_codec, cam_id, 'Tracklets')
                                              if tracklet_codec is not None else None)

        # PARTS — each its own readings' writer
        self.video: StreamMeter = StreamMeter(sensor, 'video')
        self.depth: StreamMeter | None = StreamMeter(depth, 'depth') if depth is not None else None
        self.imu: ImuReadout | None = ImuReadout(imu) if imu is not None else None
        self.recording: RecordingPart = RecordingPart(player.settings)
        self.parts: CameraParts = CameraParts(settings, self.video, self.depth, self.imu, self.recording, name=f'camera {cam_id}')
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='replay frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='replay tracklets')
        self.frames.add_callback(self._emit_frame)
        if self.tracklets is not None:
            self.tracklets.add_callback(self._emit_tracklets)

    # ── CameraSource ───────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self.running

    def start(self) -> None:
        """Hooks its replays into the player (before it runs) and starts them."""
        self.running = self.settings.running = True
        self.frames.start()
        if self.tracklets is not None:
            self.tracklets.start()

    def stop(self) -> None:
        self.running = self.settings.running = False
        self.frames.stop()
        if self.tracklets is not None:
            self.tracklets.stop()

    def join(self, timeout: float | None = None) -> None:
        self.frames.join(timeout)
        if self.tracklets is not None:
            self.tracklets.join(timeout)

    def update(self, now: float) -> None:
        """The parts' readings and verdicts at `now` (perf_counter), and the camera's from them, on the app's tick: the
        video and the depth against `requested_fps`, the recorded tilt and roll against the app's correction."""
        self.video.update(now, self.requested_fps)
        if self.depth is not None:
            self.depth.update(now, self.requested_fps)
        imu: ImuReadout | None = self.imu
        correction: TiltCorrection | None = self.tilt_correction
        if imu is not None and correction is not None:
            imu.check(correction.rotation, correction.tilt, correction.roll)
        elif imu is not None:
            imu.uncorrected()
        self.recording.update()
        self.parts.update(self.running)

    def status(self) -> CameraStatus:
        return self.parts.status

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)

    # ── Hand-over ──────────────────────────────────────────────────────

    def _emit_frame(self, frame: CameraFrame) -> None:
        """A frame at its moment, on its replay's thread, to the callbacks: its arrival now, and the reprojection a
        camera that did not straighten it adds."""
        arrival: float = time.perf_counter()
        reprojection: Reprojection | None = None
        if frame.kind == FrameType.VIDEO:
            self.video.add(arrival, frame.timestamp)
            size: tuple[int, int] = (frame.image.shape[1], frame.image.shape[0] * 2 // 3 if frame.nv12 else frame.image.shape[0])
            self._update_tilt(frame, size)
            if not frame.straightened:
                reprojection = (self.tilt_correction.reprojection if self.tilt_correction is not None
                                else rotation_reprojection(size, self.rotation))
        elif self.depth is not None:
            self.depth.add(arrival, frame.timestamp)
        self._frame_callbacks(replace(frame, reprojection=reprojection, arrival=arrival))

    def _update_tilt(self, frame: CameraFrame, size: tuple[int, int]) -> None:
        """The recorded tilt and roll, held as the IMU's, and on the recorded lens through the app's rotation; the
        rotation alone without a reading. A clip of before, without its lens, has neither."""
        if frame.intrinsics is None:
            return
        readings: FrameReadings | None = frame.readings
        if readings is not None and self.imu is not None:
            self.imu.hold(readings.tilt, readings.roll)
        if self.tilt_correction is not None:
            self.tilt_correction.update(readings.tilt if readings is not None else math.nan,
                                        readings.roll if readings is not None else math.nan, frame.intrinsics, size)

    def _emit_tracklets(self, message: CameraTracklets) -> None:
        self._tracklet_callbacks(replace(message, arrival=time.perf_counter()))
