"""An OAK4's clip input: a recorded clip frame sent into the device where the sensor's would enter, so its model chain
and tracker run on it as on the sensor's (OAK4.md, the backend)."""

import logging
import time
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

import depthai as dai
import numpy as np

from .. import ClipFrame, FrameReadings, SourceFrame
from ..oak_device import SequenceGaps, clock_now

logger = logging.getLogger(__name__)


class ClipQueue(Protocol):
    """The host's end of the device's clip input."""
    def send(self, msg: dai.ImgFrame) -> None: ...


@dataclass(frozen=True)
class SentClip:
    """What a frame sent keeps of its recording until it comes back, and the moment it was sent."""
    readings: FrameReadings | None
    source_frame: SourceFrame
    sent: float


class ClipInput:
    """One open device's clip queue: each clip frame goes in packed NV12, stamped with its send on depthai's clock,
    numbered from 0, with the recording's lens and size as its transformation. The send is the hand-over to the device;
    what the frame had of its recording waits for its number to come back (`take`), and a gap in the numbers is a clip
    frame dropped on the way."""

    def __init__(self, queue: ClipQueue, size: tuple[int, int], intrinsics: list[list[float]] | None, cam_id: int) -> None:
        self.queue: ClipQueue = queue
        self.size: tuple[int, int] = size       # (width, height) the recording's frames have
        self.cam_id: int = cam_id
        self._transformation: dai.ImgTransformation = (dai.ImgTransformation(size[0], size[1], intrinsics)
                                                       if intrinsics is not None else dai.ImgTransformation(*size))
        self._warned_size: bool = False
        self._warned_send: bool = False
        self._next_sequence: int = 0            # the sender's thread's
        self._lock: Lock = Lock()
        self._out: dict[int, SentClip] = {}     # by sequence number: sent and not back, under the lock
        self.returned: SequenceGaps = SequenceGaps(f'cam {cam_id} clips', first=0)   # the device's output thread's

    def send(self, clip: ClipFrame) -> None:
        """The clip frame into the device; one of another size is warned of once and not sent."""
        image: np.ndarray = clip.image
        width, height = self.size
        if image.shape != (height * 3 // 2, width):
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
            self._out[sequence] = SentClip(clip.readings, clip.source_frame, time.perf_counter())
        now = clock_now()
        img.setTimestamp(now)
        img.setTimestampDevice(now)
        try:
            self.queue.send(img)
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

    def oldest_out(self) -> float | None:
        """The moment the oldest frame not back yet was sent; None while none is out."""
        with self._lock:
            return min((sent.sent for sent in self._out.values()), default=None)
