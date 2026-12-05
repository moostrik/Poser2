"""The pose pipeline's player masks: the detector's mask of each frame, its detections labeled with the slot of the
player each one is, made on the device by a `Script` after the tracker (OAK4.md, pose pipelines), and their receiver
on the host."""

import inspect
import time
from collections.abc import Callable

import depthai as dai
import numpy as np

from modules.utils import DropWarning

from .. import NO_SLOT
from ..oak_device import SequenceGaps, capture_time
from .nms import box_overlap
from .pose_crop import CROP_FORMAT

GROUPED: str = 'grouped'                # the Script's names
TRACKLETS: str = 'tracklets'
CROPS: str = 'crops'
MASKS: str = 'masks'

SAME_BOX: float = 0.9                   # the overlap at which the tracker's source detection is a kept one
MESSAGES_WAITING: int = 8
CROP_LISTS_KEPT: int = 8                # the crop lists kept for a frame whose detections come later

# The hand-over to the camera's callbacks: a frame's capture time, its mask of slots (None without one) and the slots in it
MaskEmit = Callable[[float, np.ndarray | None, frozenset[int]], None]


def player_labels(groups, boxes, tracks, slots):
    """Each detection's player slot, `NO_SLOT` for none: `groups`, each detection's kept one (`suppress`), `boxes` theirs
    (x0, y0, x1, y1), `tracks` the found tracks (device id, the box of the detection they were found as) and `slots`
    each picked player's slot by device id. A kept detection is a track's when their boxes overlap above `SAME_BOX`,
    and so are those kept as it. It runs on the device too, so it is plain arithmetic."""
    slot_of = {}
    for device_id, box in tracks:
        if device_id not in slots:
            continue
        for i, group in enumerate(groups):
            if group == i and box_overlap(boxes[i], box) > SAME_BOX:
                slot_of[i] = slots[device_id]
                break
    return [slot_of.get(group, NO_SLOT) for group in groups]


def masks_script() -> str:
    """The Script's source: for each grouped message (`add_nms`) the tracklets of its frame and the newest crop list
    up to it, which names the picked players' slots, and the message on, its labels the slots (`player_labels`). A
    frame whose tracklets did not come labels none."""
    return f"""
import struct

NO_SLOT = {NO_SLOT}
SAME_BOX = {SAME_BOX}

{inspect.getsource(box_overlap)}

{inspect.getsource(player_labels)}

try:
    crop_lists = {{}}       # the slots of each crop list by frame number: by device id
    pending = None          # tracklets of a frame after the one in hand
    while True:
        message = node.inputs['{GROUPED}'].get()
        seq = message.getSequenceNum()
        crops = node.inputs['{CROPS}'].tryGet()
        while crops is not None:
            crop_lists[crops.getSequenceNum()] = {{device_id: slot for slot, device_id, _, _, _, _
                                                  in struct.iter_unpack('{CROP_FORMAT}', bytes(crops.getData()))}}
            crops = node.inputs['{CROPS}'].tryGet()
        for old in sorted(crop_lists)[:-{CROP_LISTS_KEPT}]:
            del crop_lists[old]
        tracklets = pending
        pending = None
        while tracklets is None or tracklets.getSequenceNum() < seq:
            tracklets = node.inputs['{TRACKLETS}'].get()
        if tracklets.getSequenceNum() > seq:
            pending, tracks = tracklets, []
        else:
            tracks = [(t.id, (t.srcImgDetection.xmin, t.srcImgDetection.ymin, t.srcImgDetection.xmax, t.srcImgDetection.ymax))
                      for t in tracklets.tracklets
                      if t.status in (Tracklet.TrackingStatus.NEW, Tracklet.TrackingStatus.TRACKED)]
        listed = [n for n in crop_lists if n <= seq]
        slots = crop_lists[max(listed)] if listed else {{}}
        detections = message.detections
        labels = player_labels([d.label for d in detections], [(d.xmin, d.ymin, d.xmax, d.ymax) for d in detections],
                               tracks, slots)
        for d, label in zip(detections, labels):
            d.label = label
        message.detections = detections
        node.outputs['{MASKS}'].send(message)
except Exception as e:
    node.error(str(e))
"""


def add_player_masks(pipeline: dai.Pipeline, grouped: dai.Node.Output, tracklets: dai.Node.Output,
                     crops: dai.Node.Output) -> dai.Node.Output:
    """One message a frame inferred, stamped and numbered as it: the detector's mask, each detection labeled with its
    player's slot (`unpack_masks`)."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(masks_script())
    for name, output in ((GROUPED, grouped), (TRACKLETS, tracklets)):      # one each a frame inferred, none dropped
        script.inputs[name].setBlocking(True)
        script.inputs[name].setMaxSize(MESSAGES_WAITING)
        output.link(script.inputs[name])
    script.inputs[CROPS].setBlocking(False)
    script.inputs[CROPS].setMaxSize(MESSAGES_WAITING)
    crops.link(script.inputs[CROPS])
    return script.outputs[MASKS]


def slot_mask(indices: np.ndarray | None, labels: list[int]) -> tuple[np.ndarray | None, frozenset[int]]:
    """The mask of detection indices (255 none), its detections labeled with their slots: the mask of slots (`NO_SLOT`
    none), None without a mask, and the slots in it."""
    slots: frozenset[int] = frozenset(label for label in labels if label != NO_SLOT)
    if indices is None:
        return None, slots
    table: np.ndarray = np.full(256, NO_SLOT, np.uint8)
    table[:len(labels)] = labels
    return table[indices], slots


def unpack_masks(message: dai.ImgDetections) -> tuple[np.ndarray | None, frozenset[int]]:
    """A frame's mask message as slots (`slot_mask`)."""
    indices = message.getCvSegmentationMask()
    return slot_mask(None if indices is None else np.asarray(indices, np.uint8),
                     [int(d.label) for d in message.detections])


class PlayerMasksReceiver:
    """The host's end of the player masks: each frame's mask of slots, with the frame's capture time, to `emit`. They
    are numbered as their frame, one for each frame the detector ran on, so a number skipped is a frame the detector
    skipped or a mask dropped, counted into `drops`."""

    def __init__(self, cam_id: int, drops: DropWarning, emit: MaskEmit) -> None:
        self.cam_id: int = cam_id
        self.drops: DropWarning = drops
        self._emit: MaskEmit = emit
        self._clock_offset: float = 0.0
        self._gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} masks')

    def open(self, clock_offset: float) -> None:
        """A new pipeline, stamped through the device's `clock_offset`, its messages counted from its first."""
        self._clock_offset = clock_offset
        self._gaps = SequenceGaps(f'cam {self.cam_id} masks')

    def masks(self, name: str, msg: dai.ImgDetections) -> None:
        """The mask queue's callback."""
        self.drops.add(self._gaps.count(msg.getSequenceNum()))
        self.drops.warn(time.perf_counter())
        image, slots = unpack_masks(msg)
        self._emit(capture_time(msg, self._clock_offset), image, slots)
