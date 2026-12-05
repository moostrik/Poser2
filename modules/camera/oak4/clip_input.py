"""An OAK4's clip input: a recorded clip frame sent into the device where the sensor's would enter, so its camera pipeline
and tracker run on it as on the sensor's (OAK4.md, the backend)."""

import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from threading import Lock
from typing import Protocol

import depthai as dai
import numpy as np

from .. import ClipFrame, FrameReadings, Reprojection, SourceFrame
from ..oak_device import SequenceGaps, clock_now

from .color_warp import Warp, warp_config

logger = logging.getLogger(__name__)

FRAME_STREAM: str = 'frame'             # the clip frame's name in the message it goes in with its warp
WARP_STREAM: str = 'warp'               # and its warp's


class ClipQueue(Protocol):
    """The host's end of the device's clip input."""
    def send(self, msg: dai.ADatatype) -> None: ...


@dataclass(frozen=True)
class SentClip:
    """What a frame sent keeps of its recording until it comes back, the reprojection it is straightened by where
    the camera warps, and the moment it was sent."""
    readings: FrameReadings | None
    source_frame: SourceFrame
    reprojection: Reprojection | None
    sent: float


@dataclass(frozen=True)
class ClipDepth:
    """A recorded depth that goes out with the color frame it was recorded with, which came back with `timestamp`."""
    depth: ClipFrame
    timestamp: float
    color: SentClip


class ClipInput:
    """One open device's clip queue: each clip frame goes in packed NV12, stamped with its capture on depthai's clock,
    through the open's `clock_offset`, with its send where the recording has none, numbered from 0, with the recording's lens and size as its transformation, and with its warp in one message where
    the camera straightens it. What the frame had of its recording waits for its number to come back (`take`), and a gap in the numbers is a clip
    frame dropped on the way. A recorded depth is not sent: it waits under the number of the color frame sent last
    (`put_depth`), which the player hands over right before it, for that frame to go out (`take_depth`), and goes with a
    frame that never comes back."""

    def __init__(self, queue: ClipQueue, size: tuple[int, int], intrinsics: list[list[float]] | None, cam_id: int,
                 clock_offset: float) -> None:
        self.queue: ClipQueue = queue
        self.size: tuple[int, int] = size       # (width, height) the recording's frames have
        self.cam_id: int = cam_id
        self._clock_offset: float = clock_offset
        self._transformation: dai.ImgTransformation = (dai.ImgTransformation(size[0], size[1], intrinsics)
                                                       if intrinsics is not None else dai.ImgTransformation(*size))
        self._warned_size: bool = False
        self._warned_send: bool = False
        self._next_sequence: int = 0            # the sender's thread's
        self._lock: Lock = Lock()
        self._out: dict[int, SentClip] = {}     # by sequence number: sent and not back, under the lock
        self._last_sent: int | None = None      # the color frame handed over last, None where it was not sent; under the lock
        self._depths: dict[int, ClipFrame] = {}     # by its color frame's number, until that one went out; under the lock
        self._gone_out: int = -1                # the last color frame that went out, under the lock
        self._without_depth: tuple[float, SentClip] | None = None   # it, while it has no depth, under the lock
        self.returned: SequenceGaps = SequenceGaps(f'cam {cam_id} clips', first=0)   # the device's output thread's

    def send(self, clip: ClipFrame, warp: Warp | None = None) -> None:
        """The clip frame into the device, with the `warp` the camera straightens it by; one of another size is warned
        of once and not sent."""
        image: np.ndarray = clip.image
        width, height = self.size
        if image.shape != (height * 3 // 2, width):
            with self._lock:
                self._last_sent = None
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
            self._out[sequence] = SentClip(clip.readings, clip.source_frame, warp.reprojection if warp is not None else None,
                                           time.perf_counter())
        stamp: timedelta = timedelta(seconds=clip.timestamp - self._clock_offset) if clip.timestamp is not None else clock_now()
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

    def put_depth(self, depth: ClipFrame) -> ClipDepth | None:
        """The depth recorded with the color frame sent last, to wait for it; returned when that one went out already,
        to go out at once."""
        with self._lock:
            number: int | None = self._last_sent
            if number is None:
                return None
            if number > self._gone_out:
                self._depths[number] = depth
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
            depth: ClipFrame | None = self._depths.get(sequence)
            for number in [n for n in self._depths if n <= sequence]:
                del self._depths[number]
            self._gone_out = sequence
            self._without_depth = (timestamp, color) if depth is None else None
        return ClipDepth(depth, timestamp, color) if depth is not None else None, missed

    def oldest_out(self) -> float | None:
        """The moment the oldest frame not back yet was sent; None while none is out."""
        with self._lock:
            return min((sent.sent for sent in self._out.values()), default=None)
