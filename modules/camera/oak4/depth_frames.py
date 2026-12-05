"""DepthFrames: the OAK4's depth part, its Neural Depth's messages made into the contract's DEPTH frames, on the left
camera's view with their confidence and the `DepthAlignment` onto the video frames, each stamped with the capture time
of the video frame `DepthMatch` pairs it with."""

import logging
import time
from collections.abc import Callable
from typing import cast

import depthai as dai
from numpy import ndarray

from modules.utils import DropWarning

from .. import DepthAlignment, StreamMeter
from ..oak_device import capture_time

from .control import DepthControl
from .depth_match import DepthMatch
from .messages import output_queue
from .pipeline import DEPTH_STREAM, CONFIDENCE_STREAM
from .settings import DepthSettings

logger = logging.getLogger(__name__)

# The hand-over to the camera's callbacks: the depth image, its capture time, its arrival, its alignment, its confidence
DepthEmit = Callable[[ndarray, float, float, DepthAlignment, ndarray], None]


class DepthFrames:
    """One OAK4's depth: the camera's pipeline links its Neural Depth stage to it (`link`), whose live filters it binds
    to `settings`; each message group of depth and confidence, from the depth queue's callback thread, aligned
    and stamped and handed to `emit`; each arrival to its stream's `meter`, its drops into `drops`. Fed a recording,
    the camera's own depth is read and dropped and its filters are not sent: the recording's goes out in its place. The
    video frames tell it their capture (`video`) and, once per open, their lens (`set_lens`)."""

    def __init__(self, settings: DepthSettings, meter: StreamMeter, drops: DropWarning, device_id: str,
                 emit: DepthEmit) -> None:
        self.settings: DepthSettings = settings
        self.device_id: str = device_id
        self._emit: DepthEmit = emit
        self.drops: DropWarning = drops
        self.match: DepthMatch = DepthMatch(on_dropped=drops.add)
        self.meter: StreamMeter = meter
        self.enabled: bool = False                  # the open pipeline sends depth, live
        self._clock_offset: float = 0.0
        self._fed: bool = False                     # the open camera is fed a recording
        self._queue: dai.MessageQueue | None = None
        self._control: DepthControl | None = None
        # The video frames' transformation and lens, and the depth's alignment made from them and the first depth
        self._transformation: dai.ImgTransformation | None = None
        self._intrinsics: list[list[float]] | None = None
        self._frame_size: tuple[int, int] = (0, 0)
        self._alignment: DepthAlignment | None = None

    def open(self, clock_offset: float, fed: bool) -> None:
        """An open, before its pipeline is built: stamped through the device's `clock_offset`, `fed` a recording or
        live."""
        self._clock_offset = clock_offset
        self._fed = fed

    def link(self, depth: dai.Node.Output, config: dai.Node.Input) -> None:
        """The pipeline's Neural Depth stage (`add_depth`): its depth read, and live its filters sent at once and on
        each change."""
        if self._fed:
            self._queue = output_queue(depth, self.drop)
            return
        self._queue = output_queue(depth, self.depth)
        self._control = DepthControl(self.settings, config.createInputQueue())
        self.enabled = True

    def close(self) -> None:
        """The camera closed: its filters unbound, its queue closed, no frame waits for its depth any more; the drop
        count stays."""
        self.enabled = False
        if self._control is not None:
            self._control.close()
            self._control = None
        if self._queue is not None:
            self._queue.close()
            self._queue = None
        self.match.clear()

    def set_lens(self, transformation: dai.ImgTransformation, intrinsics: list[list[float]],
                 frame_size: tuple[int, int]) -> None:
        """The video frames' transformation and lens, which the depth is aligned onto."""
        self._transformation = transformation
        self._intrinsics = intrinsics
        self._frame_size = frame_size

    def clear_lens(self) -> None:
        """The video frames' lens is to be read again, and the alignment made again from it."""
        self._transformation = None
        self._intrinsics = None
        self._alignment = None

    def video(self, timestamp: float) -> None:
        """A video frame captured at `timestamp` went out, for its depth to be paired with."""
        if self.enabled:
            self.match.video(timestamp)
            self.drops.warn(time.perf_counter())

    def depth(self, name: str, group: dai.MessageGroup) -> None:
        """The depth queue's callback: uint16 millimeters on the left camera's view with its confidence, one message
        group of the two, stamped with the capture time of the video frame `DepthMatch` pairs it with. Until a video
        frame has said where depth lands in it, there is nothing to put it on; a depth whose video frame never came
        goes on with its own capture time, and is counted."""
        arrival: float = time.perf_counter()
        msg: dai.ImgFrame = cast(dai.ImgFrame, group[DEPTH_STREAM])
        confidence: dai.ImgFrame = cast(dai.ImgFrame, group[CONFIDENCE_STREAM])
        own: float = capture_time(msg, self._clock_offset)
        self.meter.add(arrival, own)
        alignment: DepthAlignment | None = self._depth_alignment(msg)
        if alignment is None:
            return                  # its video frame counts as one without depth
        paired: float | None = self.match.depth(own)
        self.drops.warn(arrival)
        self._emit(msg.getFrame().copy(), own if paired is None else paired, arrival, alignment,
                   confidence.getFrame().copy())

    def drop(self, name: str, group: dai.MessageGroup) -> None:
        """The depth queue's callback of a camera fed a recording: the camera's own depth, made as it is live so the
        fed pipeline is the live one, is read and dropped."""

    def _depth_alignment(self, msg: dai.ImgFrame) -> DepthAlignment | None:
        """Where the depth lands in the video frames, made once from the calibration the frames' transformations
        carry; None until a video frame has come with its lens."""
        if self._alignment is None and self._transformation is not None and self._intrinsics is not None:
            depth: dai.ImgTransformation = msg.getTransformation()
            to_color = depth.getExtrinsicsTransformationMatrixTo(self._transformation, False, dai.LengthUnit.METER)
            self._alignment = DepthAlignment(depth.getIntrinsicMatrix(), self._intrinsics, self._frame_size,
                                             [list(row) for row in to_color])
            logger.info(f'{self.device_id} depth {msg.getWidth()}x{msg.getHeight()} to the frames: '
                        f'{[round(v, 4) for v in (row[3] for row in to_color[:3])]} m')
        return self._alignment
