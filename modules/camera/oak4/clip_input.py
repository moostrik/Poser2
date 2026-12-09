"""An OAK4 fed a recording: the feed (`ClipFeed`), which takes the player's captures for one camera for as long as the
camera lives and decodes them by the camera's codec (`CameraTrackCodec`), and its clip input (`ClipInput`), which sends
a recorded color frame into the open device where the sensor's would enter, so its camera pipeline and tracker run on it as on the sensor's (OAK4.md, the backend)."""

import logging
import time
from dataclasses import dataclass, replace
from datetime import timedelta
from threading import Lock
from typing import Protocol

import depthai as dai
import numpy as np

from modules.recording import Capture, SourceFrame
from modules.utils import DropWarning

from .. import CameraFrame, CameraTrackCodec, CameraTrackInfo, ClipSource, DepthAlignment, FrameType, ImuReading, Reprojection, SensorReading
from ..oak_device import SequenceGaps

from .color_warp import Warp, warp_config

logger = logging.getLogger(__name__)

FRAME_STREAM: str = 'frame'             # the color frame's name in the message it goes in with its warp
WARP_STREAM: str = 'warp'               # and its warp's
CLIP_WINDOW: int = 30                   # the frames out and the depths waiting, at most: a second at 30 fps


class ClipQueue(Protocol):
    """The host's end of the device's clip input."""
    def send(self, msg: dai.ADatatype) -> None: ...


@dataclass(frozen=True)
class SentClip:
    """What a frame sent keeps of its recording until it comes back, and the reprojection it is straightened by where
    the camera warps."""
    imu: ImuReading | None
    sensor: SensorReading | None
    source_frame: SourceFrame
    reprojection: Reprojection | None


@dataclass(frozen=True)
class ClipDepth:
    """A recorded depth that goes out with the color frame it was recorded with, which came back with `timestamp`."""
    depth: CameraFrame
    timestamp: float
    color: SentClip


class ClipInput:
    """One open device's clip queue: each recorded color frame goes in packed NV12, stamped with its capture on
    depthai's clock, through the open's `clock_offset`, numbered from 0, with the recording's lens and size as its transformation, and with its warp in one message where
    the camera straightens it. What the frame had of its recording waits for its number to come back (`take`), and a gap in the numbers is a clip
    frame dropped on the way. A recorded depth is not sent: it waits under the number of the color frame sent last
    (`put_depth`), which the player hands over right before it, for that frame to go out (`take_depth`), and goes with a
    frame that never comes back. Both wait for the newest `CLIP_WINDOW` frames only."""

    def __init__(self, queue: ClipQueue, size: tuple[int, int], intrinsics: list[list[float]] | None, cam_id: int,
                 clock_offset: float, clip_drops: DropWarning) -> None:
        self.queue: ClipQueue = queue
        self.size: tuple[int, int] = size       # (width, height) the recording's frames have
        self.cam_id: int = cam_id
        self.clip_drops: DropWarning = clip_drops   # the camera's: a frame not sent counts into it
        self._clock_offset: float = clock_offset
        self._transformation: dai.ImgTransformation = (dai.ImgTransformation(size[0], size[1], intrinsics)
                                                       if intrinsics is not None else dai.ImgTransformation(*size))
        self._warned_size: bool = False
        self._warned_send: bool = False
        self._next_sequence: int = 0            # the sender's thread's
        self._lock: Lock = Lock()
        self._out: dict[int, SentClip] = {}     # by sequence number: sent and not back, under the lock
        self._last_sent: int | None = None      # the color frame handed over last, None where it was not sent; under the lock
        self._depths: dict[int, CameraFrame] = {}     # by its color frame's number, until that one went out; under the lock
        self._gone_out: int = -1                # the last color frame that went out, under the lock
        self._without_depth: tuple[float, SentClip] | None = None   # it, while it has no depth, under the lock
        self.returned: SequenceGaps = SequenceGaps(f'cam {cam_id} clips', first=0)   # the device's output thread's

    def send(self, clip: CameraFrame, warp: Warp | None = None) -> None:
        """A recorded color frame into the device, with the `warp` the camera straightens it by; one of another size is not
        sent, counts as a clip dropped, and is warned of once."""
        image: np.ndarray = clip.image
        width, height = self.size
        if image.shape != (height * 3 // 2, width):
            with self._lock:
                self._last_sent = None
            self.clip_drops.add()
            self.clip_drops.warn(time.perf_counter())
            if not self._warned_size:
                self._warned_size = True
                logger.warning(f'cam {self.cam_id}: a clip frame of {image.shape} is not packed NV12 of {width}x{height}, '
                               f'the recording\'s size, and is not sent (logged once an open)')
            return
        sequence: int = self._next_sequence
        self._next_sequence += 1
        img = dai.ImgFrame()
        img.setType(dai.ImgFrame.Type.NV12)
        img.setWidth(width)
        img.setHeight(height)
        img.setStride(width)
        img.fb.p1Offset = 0
        img.fb.p2Offset = img.fb.p3Offset = width * height      # the interleaved UV rows, as the camera's own frame
        img.setData(image.reshape(-1))  # pyright: ignore[reportCallIssue, reportArgumentType]
        img.setTransformation(self._transformation)
        img.setSequenceNum(sequence)
        with self._lock:
            self._last_sent = sequence
            assert clip.source_frame is not None        # a decoded capture's (`ClipFeed`)
            self._out[sequence] = SentClip(clip.imu, clip.sensor, clip.source_frame, warp.reprojection if warp is not None else None)
            if len(self._out) > CLIP_WINDOW:
                del self._out[next(iter(self._out))]        # the oldest: numbers rise in insertion order
        stamp: timedelta = timedelta(seconds=clip.timestamp - self._clock_offset)
        img.setTimestamp(stamp)
        img.setTimestampDevice(stamp)
        message: dai.ADatatype = img
        if warp is not None:
            group = dai.MessageGroup()
            group[FRAME_STREAM] = img
            group[WARP_STREAM] = warp_config(warp, self.size)
            message = group
        try:
            self.queue.send(message)
        except Exception as exc:                    # a closing device, or a lost one, which the camera opens again
            if not self._warned_send:
                self._warned_send = True
                logger.warning(f'cam {self.cam_id}: a clip frame was not sent: {exc} (logged once an open)')

    def take(self, sequence: int) -> SentClip | None:
        """What frame `sequence`, back from the device, had of its recording; the frames before it are not waited for
        any more."""
        with self._lock:
            taken: SentClip | None = self._out.get(sequence)
            for number in [n for n in self._out if n <= sequence]:
                del self._out[number]
        return taken

    def put_depth(self, depth: CameraFrame) -> ClipDepth | None:
        """The depth recorded with the color frame sent last, to wait for it; returned when that one went out already,
        to go out at once."""
        with self._lock:
            number: int | None = self._last_sent
            if number is None:
                return None
            if number > self._gone_out:
                self._depths[number] = depth
                if len(self._depths) > CLIP_WINDOW:
                    del self._depths[next(iter(self._depths))]
                return None
            if number < self._gone_out or self._without_depth is None:
                return None
            timestamp, color = self._without_depth
            self._without_depth = None
            return ClipDepth(depth, timestamp, color)

    def take_depth(self, sequence: int, timestamp: float, color: SentClip) -> tuple[ClipDepth | None, bool]:
        """Color frame `sequence` went out with `timestamp`: the depth recorded with it, where it is in, and whether the
        one that went out before it never had its depth."""
        with self._lock:
            missed: bool = self._without_depth is not None
            depth: CameraFrame | None = self._depths.get(sequence)
            for number in [n for n in self._depths if n <= sequence]:
                del self._depths[number]
            self._gone_out = sequence
            self._without_depth = (timestamp, color) if depth is None else None
        return ClipDepth(depth, timestamp, color) if depth is not None else None, missed


class FedCamera(Protocol):
    """What a clip feed needs of the camera it feeds."""
    running: bool

    def take_clip_info(self, info: CameraTrackInfo) -> None:
        """The recording's camera info, once, before its first frame."""
        ...

    def clip_warp(self, imu: ImuReading | None) -> Warp | None:
        """The warp a clip frame with the IMU reading `imu` goes in with; None where the camera does not straighten it."""
        ...

    def emit_clip_depth(self, image: np.ndarray, timestamp: float, arrival: float, confidence: np.ndarray | None,
                        alignment: DepthAlignment | None, sent: SentClip) -> None:
        """A recorded depth, handed on with the color frame it went out with."""
        ...


class ClipFeed:
    """A recording fed through one OAK4 camera, for as long as the camera lives: it takes the player's captures of its
    camera and its first one's camera info, holds the recording's info, and owns the open device's `ClipInput` (`open`, `close`). A
    recorded depth goes on with the color frame it was recorded with, where the camera hands on depth. A gap in the
    numbers of the frames back and a frame not sent count into `clip_drops`, a color frame that went out without its recorded depth into
    `depth_drops`."""

    def __init__(self, clips: ClipSource, camera: FedCamera, cam_id: int, depth: bool, clip_drops: DropWarning,
                 depth_drops: DropWarning) -> None:
        self.clips: ClipSource = clips
        self.camera: FedCamera = camera
        self.cam_id: int = cam_id
        self.depth: bool = depth                    # the camera hands on depth
        self.clip_drops: DropWarning = clip_drops
        self.depth_drops: DropWarning = depth_drops
        self.info: CameraTrackInfo | None = None    # the recording's, before the first open
        self.codec: CameraTrackCodec = CameraTrackCodec(depth)      # decodes what a capture holds
        self.input: ClipInput | None = None         # the open device's clip queue
        self._returning: ClipInput | None = None    # the input the frame back now came from; the video queue's thread's

    def start(self) -> None:
        """Takes the player's callbacks, once: the player has no way to take them back."""
        self.clips.add_capture_callback(self._capture_callback)
        self.clips.add_info_callback(self._info_callback)

    @property
    def raw(self) -> bool:
        """The recording's frames are not straight (`CameraTrackInfo.straightened` False)."""
        return self.info is not None and self.info.straightened is False

    def open(self, queue: ClipQueue, size: tuple[int, int], clock_offset: float) -> None:
        """The open device's clip queue, for frames of `size`, stamped through the open's `clock_offset`."""
        info: CameraTrackInfo | None = self.info
        self.input = ClipInput(queue, size, info.intrinsics if info is not None else None, self.cam_id, clock_offset,
                               self.clip_drops)

    def close(self) -> None:
        self.input = None

    def take(self, sequence: int, arrival: float) -> SentClip | None:
        """Frame `sequence`, back from the device at `arrival`: what it had of its recording; a gap in the numbers before
        it counts as clips dropped."""
        clip_input: ClipInput | None = self.input
        self._returning = clip_input
        if clip_input is None:
            return None
        self.clip_drops.add(clip_input.returned.count(sequence))
        self.clip_drops.warn(arrival)
        return clip_input.take(sequence)

    def take_depth(self, sequence: int, timestamp: float, sent: SentClip, arrival: float) -> None:
        """Color frame `sequence`, taken back as `sent`, went out with `timestamp`: the depth recorded with it goes on,
        and the color frame before it, gone out without its depth, counts as a depth dropped where the recording holds
        depth."""
        clip_input: ClipInput | None = self._returning
        if clip_input is None:
            return
        recorded, missed = clip_input.take_depth(sequence, timestamp, sent)
        self._emit_depth(recorded)
        if missed and self.info is not None and self.info.depth:
            self.depth_drops.add()
            self.depth_drops.warn(arrival)

    def _capture_callback(self, capture: Capture) -> None:
        """The player's capture of this camera, decoded, its color to the open device's clip input; nothing while it
        is closed. Its depth, where the camera hands on depth, waits there for its color frame to come back."""
        clip_input: ClipInput | None = self.input
        if not self.camera.running or clip_input is None or capture.cam_id != self.cam_id:
            return
        for frame in self.codec.decode(capture):
            if frame.kind == FrameType.DEPTH:
                if self.depth:
                    self._emit_depth(clip_input.put_depth(frame))
            else:
                clip_input.send(replace(frame, source_frame=capture.source_frame), self.camera.clip_warp(frame.imu))

    def _emit_depth(self, depth: ClipDepth | None) -> None:
        """A recorded depth, at its color frame's return or at once after it, with that frame's stamp."""
        if depth is None:
            return
        arrival: float = time.perf_counter()
        self.camera.emit_clip_depth(depth.depth.image, depth.timestamp, arrival, depth.depth.confidence,
                                    self.info.alignment if self.info is not None else None, depth.color)

    def _info_callback(self, capture: Capture) -> None:
        """The recording's first capture of this camera, on the player's thread, before it goes out: its camera info."""
        if capture.cam_id != self.cam_id:
            return
        self.info = CameraTrackInfo.of(capture.headers)
        self.camera.take_clip_info(self.info)
