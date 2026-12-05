"""The non-maximum suppression of a detector whose parser runs none (YOLO26's one-to-one head), on the device by a
`Script` between the parser and the tracker (OAK4.md, pose pipelines)."""

import inspect
import struct
from dataclasses import dataclass

import depthai as dai

DETECTIONS: str = 'detections'          # the Script's names
SETTINGS: str = 'settings'
KEPT: str = 'kept'
GROUPED: str = 'grouped'

SETTINGS_FORMAT: str = '<d'             # the overlap above which the less confident of two boxes goes
DETECTIONS_WAITING: int = 4


@dataclass
class NmsNodes:
    """The suppression's ends in the pipeline: the kept detections, the parser's message with each detection's label
    the index of the detection it is kept as (`suppress`), its mask untouched, and the overlap's input."""
    kept: dai.Node.Output
    grouped: dai.Node.Output
    settings: dai.Node.Input


def box_overlap(a, b):
    """The intersection over union of two boxes (x0, y0, x1, y1). It runs on the device too, so it is plain arithmetic."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0.0 or height <= 0.0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def suppress(detections, overlap):
    """For each detection (label, confidence, x0, y0, x1, y1) the index of the one it is kept as: its own when kept, else
    that of the first more confident kept one of its label it overlaps more than `overlap`; greedy by confidence. It runs
    on the device too, so it is plain arithmetic."""
    kept_as = [0] * len(detections)
    kept = []
    for i in sorted(range(len(detections)), key=lambda i: -detections[i][1]):
        kept_as[i] = i
        for k in kept:
            if detections[k][0] == detections[i][0] and box_overlap(detections[k][2:], detections[i][2:]) > overlap:
                kept_as[i] = k
                break
        if kept_as[i] == i:
            kept.append(i)
    return kept_as


def pack_overlap(overlap: float) -> bytes:
    """The overlap, as the Script takes it."""
    return struct.pack(SETTINGS_FORMAT, overlap)


def nms_script(overlap: float) -> str:
    """The Script's source: for each parser message the kept detections, stamped and numbered as it, for the tracker,
    and the message itself, each detection's label the index of the one it is kept as; `overlap` until settings come."""
    return f"""
import struct

{inspect.getsource(box_overlap)}

{inspect.getsource(suppress)}

try:
    overlap = {overlap!r}
    while True:
        message = node.inputs['{DETECTIONS}'].get()
        setting = node.inputs['{SETTINGS}'].tryGet()
        if setting is not None:
            overlap = struct.unpack('{SETTINGS_FORMAT}', bytes(setting.getData()))[0]
        detections = message.detections
        kept_as = suppress([(d.label, d.confidence, d.xmin, d.ymin, d.xmax, d.ymax) for d in detections], overlap)
        kept = ImgDetections()
        kept.detections = [d for i, d in enumerate(detections) if kept_as[i] == i]
        transformation = message.getTransformation()
        if transformation is not None:
            kept.setTransformation(transformation)
        kept.setTimestamp(message.getTimestamp())
        kept.setTimestampDevice(message.getTimestampDevice())
        kept.setSequenceNum(message.getSequenceNum())
        node.outputs['{KEPT}'].send(kept)
        for i, d in enumerate(detections):
            d.label = kept_as[i]
        message.detections = detections
        node.outputs['{GROUPED}'].send(message)
except Exception as e:
    node.error(str(e))
"""


def add_nms(pipeline: dai.Pipeline, detections: dai.Node.Output, overlap: float) -> NmsNodes:
    """The suppression on the parser's `detections`, at `overlap` until the host sends its own."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(nms_script(overlap))
    script.inputs[DETECTIONS].setBlocking(True)         # each detection message has its kept ones
    script.inputs[DETECTIONS].setMaxSize(DETECTIONS_WAITING)
    script.inputs[SETTINGS].setBlocking(False)
    script.inputs[SETTINGS].setMaxSize(1)
    detections.link(script.inputs[DETECTIONS])
    return NmsNodes(script.outputs[KEPT], script.outputs[GROUPED], script.inputs[SETTINGS])
