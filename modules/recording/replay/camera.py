"""A camera fed from recordings without a device: the `Player`'s clip frames, handed over as the camera
delivered them, and the players in them as the camera's tracklets.

A frame is stamped with its capture on the play's clock (`PlayClock`), arriving as late after it as it
came live, and goes on as the camera delivered it: the mirror as recorded, depth frames with the recorded
alignment, and the reprojection in the app's `projection` through its `mount` (the recording keeps neither), with `tilt` of the recorded tilt
plus the live offset and the recorded roll on the recorded lens, for a chunk
whose video was not straightened when delivered (`ChunkInfo.straightened`). It carries the recorded readings and
lens, so a recording played can be recorded again as it was. The device's warp is not applied here: a replay plays
what was recorded.

A recording that keeps the tracklets plays them: each frame's after its recorded latency, stamped with the frame's
capture, from this camera's own thread; `straightened` where the chunk says its tracklets are in the straight image,
so nothing straightens them again, as the camera gave them in a chunk without `straightened`. It makes no data of its
own: whether an app uses them or its host detection's is the app's choice.
"""

import heapq
import logging
import math
import time
from dataclasses import replace
from threading import Lock, Thread
from typing import Callable, Protocol

from modules.camera import CameraFrame, CameraTracklet, ClipFrame, ClipFrameCallback, CameraTracklets, CameraFrameCallback, DepthAlignment, FrameReadings, FrameType, \
    Projection, RigCameraReadings, TiltCorrection, TiltCorrectionSettings, TrackletCallback, Reprojection, mount_reprojection
from modules.utils import FPS, Broadcast, Waker

from ..chunk import ChunkInfo, FrameMetadata

logger = logging.getLogger(__name__)


class PlayerFeed(Protocol):
    """What the replay camera needs of a player: its frames, its jumps, a chunk's info, and whether video comes as
    NV12 (`modules.recording.Player`)."""
    nv12: bool
    def add_frame_callback(self, callback: ClipFrameCallback) -> None: ...
    def add_jump_callback(self, callback: Callable[[], None]) -> None: ...
    def get_chunk_info(self, cam_id: int) -> ChunkInfo | None: ...


class Camera:
    def __init__(self, player: PlayerFeed, readings: RigCameraReadings, cam_id: int = 0,
                 tilt: TiltCorrectionSettings | None = None, mount: int = 0,
                 projection: Projection = Projection.PERSPECTIVE) -> None:
        self.cam_id: int = cam_id
        self.readings: RigCameraReadings = readings     # its only settings: the lens comes with the recording
        self.player: PlayerFeed = player
        self.running: bool = False
        self.mount: int = mount                         # the app's: the recording keeps no mount, nor projection
        self.tilt_correction: TiltCorrection | None = (TiltCorrection(tilt, mount, projection) if tilt is not None
                                                       else None)
        self._video_timestamp: float | None = None     # the stamp of the recorded frame being handed over

        # The recorded tracklets waiting for their moment: (due, order, message), on this camera's thread
        self._waiting: list[tuple[float, int, CameraTracklets]] = []
        self._order: int = 0
        self._lock: Lock = Lock()
        self._waker: Waker = Waker()
        self._thread: Thread | None = None

        self.video_fps: FPS = FPS()
        self.tracklet_fps: FPS = FPS()
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='replay frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='replay tracklets')

    # ── CameraSource ───────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self.running

    def start(self) -> None:
        """Hooks into the player (before it runs), and starts the thread the recorded tracklets go out on; the frames
        come on the player's threads."""
        self.player.add_frame_callback(self._clip_callback)
        self.player.add_jump_callback(self._on_jump)
        self.running = True
        self._thread = Thread(target=self._send_recorded, daemon=True, name=f'ReplayTracklets{self.cam_id}')
        self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self.running = False
            self._waiting.clear()
        self._waker.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                return
        self._waker.close()

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        if self.running:
            logger.warning('cannot add callback while camera is running')
            return
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: TrackletCallback) -> None:
        if self.running:
            logger.warning('cannot add callback while camera is running')
            return
        self._tracklet_callbacks.add_callback(callback)

    # ── Hand-over ──────────────────────────────────────────────────────

    def _clip_callback(self, clip: ClipFrame) -> None:
        """A clip frame, on the player's thread, to the callbacks: stamped with its capture on the play's clock,
        or its hand-over for a recording without metadata, and its hand-over as its arrival; a depth with its
        confidence. The player hands a recorded frame's video first, so its depth takes the video's stamp: one
        capture, one time."""
        if not self.running or clip.cam_id != self.cam_id:
            return
        frame_type: FrameType = clip.kind
        captured: float | None = clip.timestamp
        metadata: FrameMetadata | None = clip.metadata if isinstance(clip.metadata, FrameMetadata) else None
        arrival: float = time.perf_counter()
        info: ChunkInfo | None = self.player.get_chunk_info(self.cam_id)
        if frame_type == FrameType.VIDEO:
            self._video_timestamp = captured if captured is not None else arrival
            self.video_fps.processed()
            self.readings.video_fps = self.video_fps.get_rate_average()
            self.readings.video_min_fps = self.video_fps.get_rate_minimum()
            self._update_tilt(metadata.readings if metadata is not None else None, info)
        # The player hands a frame's tracks with one stamp; without metadata the depth takes its video's
        timestamp: float = captured if captured is not None else self._video_timestamp if self._video_timestamp is not None else arrival
        straight: bool = info is not None and info.straightened is True        # straightened when delivered
        reprojection: Reprojection | None = None
        if info is not None and not straight:
            reprojection = (self.tilt_correction.reprojection if self.tilt_correction is not None
                            else mount_reprojection((info.width, info.height), self.mount))
        alignment: DepthAlignment | None = info.depth_alignment if frame_type == FrameType.DEPTH and info is not None else None
        mirror: bool = info.mirror if info is not None else False
        readings: FrameReadings | None = metadata.readings if frame_type == FrameType.VIDEO and metadata is not None else None
        intrinsics: list[list[float]] | None = info.intrinsics if info is not None else None
        nv12: bool = frame_type == FrameType.VIDEO and self.player.nv12
        frame = CameraFrame(cam_id=self.cam_id, kind=frame_type, image=clip.image, timestamp=timestamp, nv12=nv12, mirror=mirror,
                            reprojection=reprojection, readings=readings, intrinsics=intrinsics, alignment=alignment, arrival=arrival,
                            confidence=clip.confidence)
        self._frame_callbacks(frame)
        if frame_type == FrameType.VIDEO and metadata is not None:
            self._queue_recorded(metadata, timestamp, info is not None and info.straightened is not None)

    def _update_tilt(self, readings: FrameReadings | None, info: ChunkInfo | None) -> None:
        """The recorded tilt and roll on the recorded lens, through the app's mount; the mount alone without a
        reading."""
        if info is None:
            return
        if readings is not None:
            self.readings.tilt_measured = readings.tilt
            self.readings.roll_measured = readings.roll
        if self.tilt_correction is not None:
            self.tilt_correction.update(readings.tilt if readings is not None else math.nan,
                                        readings.roll if readings is not None else math.nan, info.intrinsics,
                                        (info.width, info.height))
            self.readings.tilt_corrected = self.tilt_correction.tilt
            self.readings.roll_corrected = self.tilt_correction.roll

    # ── The recorded tracklets ─────────────────────────────────────────

    def _on_jump(self) -> None:
        """The player starts somewhere that does not follow what played (a loop, a seek): what still waits
        belongs to the frames before it, and is dropped."""
        with self._lock:
            self._waiting.clear()

    def _queue_recorded(self, metadata: FrameMetadata, timestamp: float, straightened: bool) -> None:
        """The frame's recorded tracklets, due their recorded latency after its stamp, `straightened` where they are
        in the straight image; none for a frame no tracklets came for."""
        with self._lock:
            if metadata.tracklets is None:
                return
            tracklets: list[CameraTracklet] = [CameraTracklet(cam_id=self.cam_id, id=t.id, status=t.status, roi=t.roi, age=t.age,
                                                              timestamp=timestamp, keypoints=t.keypoints) for t in metadata.tracklets]
            message = CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets, straightened=straightened)
            due: float = timestamp + (metadata.tracklet_latency or 0.0)
            heapq.heappush(self._waiting, (due, self._order, message))
            self._order += 1
        self._waker.set()

    def _send_recorded(self) -> None:
        """This camera's thread: each waiting message out at its moment, stamped with its arrival."""
        while True:
            with self._lock:
                if not self.running:
                    return
                due: float | None = self._waiting[0][0] if self._waiting else None
                message: CameraTracklets | None = None
                if due is not None and due <= time.perf_counter():
                    _, _, message = heapq.heappop(self._waiting)
            if message is None:
                self._waker.wait(due)
                continue
            try:
                self._emit_tracklets(replace(message, arrival=time.perf_counter()))
            except Exception:
                logger.exception("Replay camera %d: tracklets not sent", self.cam_id)

    def _emit_tracklets(self, message: CameraTracklets) -> None:
        self.tracklet_fps.processed()
        self.readings.tracker_fps = self.tracklet_fps.get_rate_average()
        self.readings.tracklets = len(message.tracklets)
        self._tracklet_callbacks(message)
