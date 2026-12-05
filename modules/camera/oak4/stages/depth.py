"""The Neural Depth stage: on the camera Neural Depth off the stereo pair, a `DepthModel`, on the left camera's view
(aligned to the frame on the PC), and on the PC `DepthControl`, which sends it its filters (OAK4.md, depth)."""

import logging
from datetime import timedelta
from enum import IntEnum
from typing import Any

import depthai as dai

from modules.settings import Field

from ..depth_match import CAPTURE_TOLERANCE
from ..sensor import STEREO_SOCKETS, STEREO_SIZE, FAR_LIMIT_M, NO_FAR_LIMIT_MM
from ..settings import DepthSettings

logger = logging.getLogger(__name__)

DEPTH_STREAM: str = 'depth'             # the depth's name in the depth's message group
CONFIDENCE_STREAM: str = 'confidence'   # its confidence's


class DepthModel(IntEnum):
    """The Neural Depth model on the camera, by its input size: the sizes that hold 60 fps beside the color frames."""
    NEURAL_288 = 1      # 288x180
    NEURAL_384 = 2      # 384x240
    NEURAL_480 = 3      # 480x300


DEPTH_MODELS: dict[DepthModel, dai.DeviceModelZoo] = {
    DepthModel.NEURAL_288: dai.DeviceModelZoo.NEURAL_DEPTH_288X180,
    DepthModel.NEURAL_384: dai.DeviceModelZoo.NEURAL_DEPTH_384X240,
    DepthModel.NEURAL_480: dai.DeviceModelZoo.NEURAL_DEPTH_480X300,
}


def add_depth(pipeline: dai.Pipeline, fps: float, model: DepthModel) -> tuple[dai.Node.Output, dai.Node.Input]:
    """Neural Depth off the stereo pair, on the left camera's view, aligned on the GPU and not by `ImageAlign` (OAK4.md,
    depth); returns one message group a frame, its depth (`DEPTH_STREAM`) with its confidence (`CONFIDENCE_STREAM`),
    and the config input, for the camera's depth part (`DepthFrames.link`)."""
    logger.info("OAK4 depth: %s", model.name)
    left, right = [pipeline.create(dai.node.Camera).build(socket, sensorFps=fps).requestOutput(STEREO_SIZE, fps=fps)
                   for socket in STEREO_SOCKETS]
    neural: dai.node.NeuralDepth = pipeline.create(dai.node.NeuralDepth).build(left, right, DEPTH_MODELS[model])
    sync: dai.node.Sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(timedelta(seconds=CAPTURE_TOLERANCE))
    neural.depth.link(sync.inputs[DEPTH_STREAM])
    neural.confidence.link(sync.inputs[CONFIDENCE_STREAM])
    return sync.out, neural.inputConfig


class DepthControl:
    """Binds one camera's depth fields for as long as the device is open: every change sends all of
    them in one message, which is what Neural Depth takes. The callbacks run on the panel's thread."""

    def __init__(self, settings: DepthSettings, queue: dai.InputQueue) -> None:
        self.settings: DepthSettings = settings
        self.queue: dai.InputQueue = queue
        self._fields: list[Field[Any]] = [DepthSettings.confidence, DepthSettings.edge, DepthSettings.temporal_filter, DepthSettings.temporal_alpha,
                              DepthSettings.temporal_delta, DepthSettings.near, DepthSettings.far]
        for field in self._fields:
            self.settings.bind(field, self._send)
        self._send()

    def close(self) -> None:
        for field in self._fields:
            self.settings.unbind(field, self._send)
        self._fields = []

    def build_message(self) -> dai.NeuralDepthConfig:
        s: DepthSettings = self.settings
        message = dai.NeuralDepthConfig()
        message.setConfidenceThreshold(s.confidence)
        message.setEdgeThreshold(s.edge)
        message.postProcessing.temporalFilter.enable = s.temporal_filter
        message.postProcessing.temporalFilter.alpha = s.temporal_alpha
        message.postProcessing.temporalFilter.delta = s.temporal_delta
        message.postProcessing.thresholdFilter.minRange = round(s.near * 1000.0)
        message.postProcessing.thresholdFilter.maxRange = NO_FAR_LIMIT_MM if s.far >= FAR_LIMIT_M else round(s.far * 1000.0)
        return message

    def _send(self, value=None) -> None:
        try:
            self.queue.send(self.build_message())
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'depth settings not sent: {exc}')
