"""A camera fed from recordings without a device: the `Player`'s clip frames, handed over as the camera
delivered them, and the players in them as the camera's tracklets.

A frame is stamped with its capture on the play's clock (`PlayClock`), at which the player hands it over, and is held
back by its recorded latency, so it arrives as late after its capture as it came live. It goes on as the camera delivered it: the mirror as recorded, depth frames with the recorded
alignment, and the reprojection in the app's `projection` through its `rotation` (the recording keeps neither), with
the app's `tilt_correction` of the recorded tilt past the app's `view_tilt` and the recorded roll on the recorded
lens, for a chunk
whose video was not straightened when delivered (`ChunkInfo.straightened`). It carries the recorded readings and
lens, so a recording played can be recorded again as it was. The device's warp is not applied here: a replay plays
what was recorded. Its parts write what the recording says of them, its video's and depth's rates and its tilt and
roll, into the groups it is given: a live camera's own in a rig app, a `ReplayCameraSettings` of its own in smile.

A recording that keeps the tracklets plays them: each frame's after its recorded latency, stamped with the frame's
capture, marked `straightened`: they are in the straight image, so nothing straightens
them again. One that keeps the players a camera that picks its players held hands them on with them, as recorded,
their times on the play's clock: it runs nothing of the camera's. A recording that keeps the poses plays them too, as a camera that poses its players hands them over: each
frame's after its recorded latency, no sooner than the frame's before it, none for a frame recorded without. The frames,
the tracklets and the poses go out from this camera's own thread. It makes no data of its own: whether an app uses them or its host detection's is the app's choice.
"""

import heapq
import logging
import math
import time
from dataclasses import dataclass, replace
from threading import Lock, Thread
from typing import Callable, Protocol

import numpy as np

from modules.camera import CameraFrame, CameraPose, CameraPoses, CameraPosesCallback, CameraTracklet, ClipFrame, ClipFrameCallback, CameraTracklets, CameraFrameCallback, DepthAlignment, FrameReadings, FrameType, \
    CameraParts, CameraStatus, ImuReadout, ImuReadoutSettings, SourceSettings, StreamMeter, StreamSettings, TiltCorrection, CameraTrackletCallback, \
    Reprojection, rotation_reprojection, TrackletDict
from modules.utils import Broadcast, Rect, Waker

from ..chunk import ChunkInfo, FrameMetadata, PoseArrays

logger = logging.getLogger(__name__)


class PlayerFeed(Protocol):
    """What the replay camera needs of a player: its frames, its jumps, a chunk's info, and whether video comes as
    NV12 (`modules.recording.Player`)."""
    nv12: bool
    def add_frame_callback(self, callback: ClipFrameCallback) -> None: ...
    def add_jump_callback(self, callback: Callable[[], None]) -> None: ...
    def get_chunk_info(self, cam_id: int) -> ChunkInfo | None: ...


def recorded_poses(poses: PoseArrays) -> list[CameraPose]:
    """The recorded poses as a camera's: the points, recorded in their box, in the frame; one whose box was missing
    without."""
    found: list[CameraPose] = []
    for track_id, (box, points) in poses.items():
        missing: bool = bool(np.isnan(box).any())
        in_frame: np.ndarray = points.copy()
        in_frame[:, :2] = points[:, :2] * box[2:] + box[:2]
        found.append(CameraPose(track_id, in_frame, None if missing else Rect(*(float(v) for v in box))))
    return found


@dataclass(frozen=True)
class HeldFrame:
    """A clip frame that waits for its moment: its chunk's info as it came in, and its stamp."""
    clip: ClipFrame
    info: ChunkInfo | None
    timestamp: float


class Camera:
    def __init__(self, player: PlayerFeed, settings: SourceSettings, sensor: StreamSettings, imu: ImuReadoutSettings | None = None,
                 depth: StreamSettings | None = None, cam_id: int = 0, tilt_correction: TiltCorrection | None = None,
                 rotation: int = 0, requested_fps: float | None = None) -> None:
        """`settings`, `sensor`, `imu`, `depth`: the groups its verdict, its video, its tilt and roll and its depth go
        into, None for a part it does not show; the lens comes with the recording. `tilt_correction`: the app camera's,
        its rotation and projection the app's; `rotation` the app's, for a chunk played without one. `requested_fps`:
        the rate its streams are judged against, None for none."""
        self.cam_id: int = cam_id
        self.settings: SourceSettings = settings
        self.requested_fps: float | None = requested_fps
        self.player: PlayerFeed = player
        self.running: bool = False
        self.rotation: int = rotation                         # the app's: the recording keeps no rotation, nor projection
        self.tilt_correction: TiltCorrection | None = tilt_correction
        self._video_timestamp: float | None = None     # the stamp of the recorded frame being handed over

        # The frames, the recorded tracklets and the recorded poses waiting for their moment: (due, order, item), on this camera's thread
        self._waiting: list[tuple[float, int, HeldFrame | CameraTracklets | CameraPoses]] = []
        self._order: int = 0
        self._last_due: float = -math.inf               # the newest frame's moment, until a jump
        self._last_poses_due: float = -math.inf         # the newest poses' moment, until a jump
        self._lock: Lock = Lock()
        self._waker: Waker = Waker()
        self._thread: Thread | None = None

        # PARTS — each its own readings' writer
        self.video: StreamMeter = StreamMeter(sensor, 'video')
        self.depth: StreamMeter | None = StreamMeter(depth, 'depth') if depth is not None else None
        self.imu: ImuReadout | None = ImuReadout(imu) if imu is not None else None
        self.parts: CameraParts = CameraParts(settings, self.video, self.depth, self.imu)
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='replay frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='replay tracklets')
        self._poses_callbacks: Broadcast[[CameraPoses]] = Broadcast(name='replay poses')

    # ── CameraSource ───────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self.running

    def start(self) -> None:
        """Hooks into the player (before it runs), and starts the thread the frames, the recorded tracklets and poses go
        out on; the frames come in on the player's threads."""
        self.player.add_frame_callback(self._clip_callback)
        self.player.add_jump_callback(self._on_jump)
        self.running = self.settings.running = True
        self._thread = Thread(target=self._send_recorded, daemon=True, name=f'ReplayCamera{self.cam_id}')
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self.running = self.settings.running = False
            self._waiting.clear()
        self._waker.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                return
        self._waker.close()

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
        self.parts.update(self.running)

    def status(self) -> CameraStatus:
        return self.parts.status

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        if self.running:
            logger.warning('cannot add callback while camera is running')
            return
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        if self.running:
            logger.warning('cannot add callback while camera is running')
            return
        self._tracklet_callbacks.add_callback(callback)

    def add_poses_callback(self, callback: CameraPosesCallback) -> None:
        """Each frame's recorded poses, empty with nobody in it."""
        if self.running:
            logger.warning('cannot add callback while camera is running')
            return
        self._poses_callbacks.add_callback(callback)

    # ── Hand-over ──────────────────────────────────────────────────────

    def _clip_callback(self, clip: ClipFrame) -> None:
        """A clip frame, on the player's thread: it waits for its recorded latency, no sooner out than the frame before
        it, one without a recorded latency at once. Stamped with its capture on the play's clock, or its hand-over for
        a recording without metadata. The player hands a recorded frame's video first, so its depth takes the video's
        stamp: one capture, one time."""
        if not self.running or clip.cam_id != self.cam_id:
            return
        info: ChunkInfo | None = self.player.get_chunk_info(self.cam_id)
        metadata: FrameMetadata | None = clip.metadata if isinstance(clip.metadata, FrameMetadata) else None
        handed: float = time.perf_counter()
        # The player hands a frame's tracks with one stamp; without metadata the depth takes its video's
        timestamp: float = clip.timestamp if clip.timestamp is not None else handed
        if clip.kind == FrameType.VIDEO:
            self._video_timestamp = timestamp
        elif clip.timestamp is None and self._video_timestamp is not None:
            timestamp = self._video_timestamp
        latency: float | None = metadata.video_latency if metadata is not None else None
        due: float = timestamp + latency if latency is not None else handed
        with self._lock:
            if not self.running:
                return
            self._last_due = max(due, self._last_due)
            self._push(self._last_due, HeldFrame(clip, info, timestamp))
        self._waker.set()

    def _emit_frame(self, held: HeldFrame) -> None:
        """A frame at its moment, on this camera's thread, to the callbacks: its arrival now; a depth with its
        confidence. The tracklets and the poses recorded of it wait for theirs."""
        clip, info, timestamp = held.clip, held.info, held.timestamp
        frame_type: FrameType = clip.kind
        metadata: FrameMetadata | None = clip.metadata if isinstance(clip.metadata, FrameMetadata) else None
        arrival: float = time.perf_counter()
        if frame_type == FrameType.VIDEO:
            self.video.add(arrival, timestamp)
            self._update_tilt(metadata.readings if metadata is not None else None, info)
        if frame_type == FrameType.DEPTH and self.depth is not None:
            self.depth.add(arrival, timestamp)
        straight: bool = info is None or info.straightened      # when delivered; without info nothing is straightened again
        reprojection: Reprojection | None = None
        if info is not None and not straight:
            reprojection = (self.tilt_correction.reprojection if self.tilt_correction is not None
                            else rotation_reprojection((info.width, info.height), self.rotation))
        alignment: DepthAlignment | None = info.depth_alignment if frame_type == FrameType.DEPTH and info is not None else None
        mirror: bool = info.mirror if info is not None else False
        readings: FrameReadings | None = metadata.readings if frame_type == FrameType.VIDEO and metadata is not None else None
        intrinsics: list[list[float]] | None = info.intrinsics if info is not None else None
        nv12: bool = frame_type == FrameType.VIDEO and self.player.nv12
        frame = CameraFrame(cam_id=self.cam_id, kind=frame_type, image=clip.image, timestamp=timestamp, nv12=nv12, mirror=mirror,
                            reprojection=reprojection, readings=readings, intrinsics=intrinsics, alignment=alignment, arrival=arrival,
                            confidence=clip.confidence, straightened=straight and frame_type == FrameType.VIDEO)
        self._frame_callbacks(frame)
        if frame_type == FrameType.VIDEO and metadata is not None:
            self._queue_recorded(metadata, timestamp)

    def _update_tilt(self, readings: FrameReadings | None, info: ChunkInfo | None) -> None:
        """The recorded tilt and roll, held as the IMU's, and on the recorded lens through the app's rotation; the
        rotation alone without a reading."""
        if info is None:
            return
        if readings is not None and self.imu is not None:
            self.imu.hold(readings.tilt, readings.roll)
        if self.tilt_correction is not None:
            self.tilt_correction.update(readings.tilt if readings is not None else math.nan,
                                        readings.roll if readings is not None else math.nan, info.intrinsics,
                                        (info.width, info.height))

    # ── What waits for its moment ──────────────────────────────────────

    def _on_jump(self) -> None:
        """The player starts somewhere that does not follow what played (a seek, another folder): what still waits
        belongs to the frames before it, and is dropped."""
        with self._lock:
            self._waiting.clear()
            self._last_due = self._last_poses_due = -math.inf

    def _queue_recorded(self, metadata: FrameMetadata, timestamp: float) -> None:
        """The frame's recorded tracklets and poses, due their recorded latency after its stamp; none for a frame none
        came for. The tracklets come with the players the camera held, where the chunk keeps them, as recorded: their
        times moved onto the play's clock as the frame's."""
        with self._lock:
            if metadata.tracklets is not None:
                tracklets: list[CameraTracklet] = [replace(t, cam_id=self.cam_id, timestamp=timestamp) for t in metadata.tracklets]
                shift: float = timestamp - metadata.timestamp
                players: TrackletDict[None] | None = None
                if metadata.players is not None:
                    players = {slot: replace(p, cam_id=self.cam_id, timestamp=p.timestamp + shift, created_at=p.created_at + shift,
                                             last_active=p.last_active + shift) for slot, p in metadata.players.items()}
                message = CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets, straightened=True,
                                          players=players)
                self._push(timestamp + (metadata.tracklet_latency or 0.0), message)
            if metadata.poses is not None:
                poses = CameraPoses(self.cam_id, timestamp, recorded_poses(metadata.poses), straightened=True)
                self._last_poses_due = max(self._last_poses_due, timestamp + (metadata.pose_latency or 0.0))
                self._push(self._last_poses_due, poses)
        self._waker.set()

    def _push(self, due: float, item: HeldFrame | CameraTracklets | CameraPoses) -> None:
        """One more that waits, under the lock; of one moment they go out in the order they came."""
        heapq.heappush(self._waiting, (due, self._order, item))
        self._order += 1

    def _send_recorded(self) -> None:
        """This camera's thread: each waiting frame, tracklets and poses out at its moment."""
        while True:
            with self._lock:
                if not self.running:
                    return
                due: float | None = self._waiting[0][0] if self._waiting else None
                item: HeldFrame | CameraTracklets | CameraPoses | None = None
                if due is not None and due <= time.perf_counter():
                    _, _, item = heapq.heappop(self._waiting)
            if item is None:
                self._waker.wait(due)
                continue
            try:
                if isinstance(item, HeldFrame):
                    self._emit_frame(item)
                elif isinstance(item, CameraPoses):
                    self._poses_callbacks(item)
                else:
                    self._emit_tracklets(replace(item, arrival=time.perf_counter()))
            except Exception:
                logger.exception("Replay camera %d: %s not sent", self.cam_id, type(item).__name__)

    def _emit_tracklets(self, message: CameraTracklets) -> None:
        self._tracklet_callbacks(message)
