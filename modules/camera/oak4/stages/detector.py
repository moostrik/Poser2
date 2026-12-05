"""The detector stage: on the camera the models' frame stretched into the detection network, on the PC
`DetectorControl`, which sends it its thresholds."""

import logging
from typing import Any

import depthai as dai

from modules.settings import Field

from ...oak_device import CameraPersonDetectorSettings
from .models import nn_frame_type
from .nms import pack_overlap

logger = logging.getLogger(__name__)


def add_detector(pipeline: dai.Pipeline, frames: dai.Node.Output, archive: dai.NNArchive,
                 detector: CameraPersonDetectorSettings) -> dai.node.DetectionNetwork:
    """The models' frame stretched into the model and the network on it, decoded by its archive's config, at the
    thresholds of `detector` until `DetectorControl` sends them: the first stage of every pipeline with models. A
    YOLO26 parser runs no NMS: the suppression (`add_nms`) runs on its detections."""
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError('the model archive names no input size')
    manip: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    manip.initialConfig.setOutputSize(size[0], size[1], dai.ImageManipConfig.ResizeMode.STRETCH)
    manip.initialConfig.setFrameType(nn_frame_type(archive))
    manip.setMaxOutputFrameSize(size[0] * size[1] * 3)
    frames.link(manip.inputImage)

    network: dai.node.DetectionNetwork = pipeline.create(dai.node.DetectionNetwork)
    network.setNNArchive(archive)
    network.setConfidenceThreshold(detector.confidence)
    network.detectionParser.setIouThreshold(detector.overlap)
    network.input.setBlocking(False)
    manip.out.link(network.input)
    return network


class DetectorControl:
    """Binds the detector's thresholds for as long as the device is open: every change sends both in one message, which
    is what the detection parser takes, and the overlap to the suppression (`nms`). The callbacks run on the panel's
    thread."""

    def __init__(self, settings: CameraPersonDetectorSettings, queue: dai.InputQueue, nms: dai.InputQueue) -> None:
        self.settings: CameraPersonDetectorSettings = settings
        self.queue: dai.InputQueue = queue
        self.nms: dai.InputQueue = nms
        self._fields: list[Field[Any]] = [settings.fields[name] for name in ('confidence', 'overlap')]
        for field in self._fields:
            self.settings.bind(field, self._send)
        self._send()

    def close(self) -> None:
        for field in self._fields:
            self.settings.unbind(field, self._send)
        self._fields = []

    def _send(self, value=None) -> None:
        message = dai.DetectionParserConfig()
        message.setConfidenceThreshold(self.settings.confidence)
        message.setIouThreshold(self.settings.overlap)
        try:
            self.queue.send(message)
            overlap = dai.Buffer()
            overlap.setData(pack_overlap(self.settings.overlap))
            self.nms.send(overlap)
        except Exception as exc:                    # a closing device; the next open applies again
            logger.warning(f'detector thresholds not sent: {exc}')
