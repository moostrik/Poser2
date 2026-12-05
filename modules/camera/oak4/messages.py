"""The device's messages on the host: the queue a stage's output is read through, and a frame's packed NV12."""

from collections.abc import Callable
from typing import Any, cast

import depthai as dai
import numpy as np

QUEUE_SIZE: int = 1         # the newest message only: one the host did not take in time is dropped, not queued


def output_queue(output: dai.Node.Output, callback: Callable[[str, Any], None]) -> dai.MessageQueue:
    """The host's end of a stage's `output`: each message, of the type the stage sends, to `callback`, on depthai's
    callback thread, the newest only. Close it with the device."""
    queue: dai.MessageQueue = output.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
    queue.addCallback(callback)
    return queue


def packed_nv12(frame: dai.ImgFrame) -> np.ndarray:
    """The frame's Y rows then its interleaved UV rows, without the chip's padding: `getData` holds
    each row at the stride and the UV below a padded plane. A new array, safe to keep."""
    width, height, stride = frame.getWidth(), frame.getHeight(), frame.getStride()
    data: np.ndarray = cast(np.ndarray, frame.getData())
    uv_start: int = stride * frame.getPlaneHeight()
    y: np.ndarray = data[:stride * height].reshape(height, stride)[:, :width]
    uv: np.ndarray = data[uv_start:uv_start + stride * (height // 2)].reshape(height // 2, stride)[:, :width]
    return np.concatenate((y, uv))
