"""The pose pipeline's gather of one frame's poses: the points the pose model found in each crop cut of it
(`add_pose_crop`), put into the frame, as one message made on the device by a `Script` (OAK4.md, pose pipelines), and
its receiver on the host."""

import inspect
import struct
import time
from collections.abc import Callable

import depthai as dai
import numpy as np

from modules.utils import DropWarning

from .. import CameraPose
from ..oak_device import SequenceGaps, capture_time
from .lost_poses import LostPoses
from .models import KEYPOINTS_OUTPUT, NUM_KEYPOINTS
from .pose_crop import CROP_FORMAT, CROPS, POSE_FORMAT, crop_box

# The hand-over to the camera's callbacks: a frame's poses and its capture time
PoseEmit = Callable[[list[CameraPose], float], None]

POSES: str = 'poses'                    # the Script's other input
GATHERED: str = 'gathered'              # and its output


def keypoints_in_frame(points, x, y, width, height):
    """A crop's points, x, y and score one after another, x and y normalized to it, in the frame: normalized to it, the
    crop's center and size given so too. It runs on the device too, so it is plain arithmetic."""
    in_frame = []
    for i in range(0, len(points), 3):
        in_frame += [x + (points[i] - 0.5) * width, y + (points[i + 1] - 0.5) * height, points[i + 2]]
    return in_frame


GATHER_SCRIPT: str = f"""
import struct

{inspect.getsource(keypoints_in_frame)}

try:
    while True:
        crops = node.inputs['{CROPS}'].get()
        packed = b''
        for slot, device_id, x, y, width, height in struct.iter_unpack('{CROP_FORMAT}', bytes(crops.getData())):
            points = node.inputs['{POSES}'].get().getTensor('{KEYPOINTS_OUTPUT}', True).ravel().tolist()
            points = keypoints_in_frame(points, x, y, width, height)
            packed += struct.pack('{POSE_FORMAT}', slot, device_id, x, y, width, height, *points)
        gathered = Buffer()
        gathered.setData(packed)
        gathered.setTimestamp(crops.getTimestamp())
        gathered.setTimestampDevice(crops.getTimestampDevice())
        gathered.setSequenceNum(crops.getSequenceNum())
        node.outputs['{GATHERED}'].send(gathered)
except Exception as e:
    node.error(str(e))
"""


def add_pose_gather(pipeline: dai.Pipeline, crops: dai.Node.Output, poses: dai.Node.Output) -> dai.Node.Output:
    """One message a frame, stamped and numbered as it: its players' slots, ids, crops and points (`unpack_poses`), as the pose model gives its outputs in the order of the crops."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(GATHER_SCRIPT)
    for name, output in ((CROPS, crops), (POSES, poses)):       # none dropped without the other
        script.inputs[name].setBlocking(True)
        output.link(script.inputs[name])
    return script.outputs[GATHERED]


def unpack_poses(data: bytes) -> list[CameraPose]:
    """The poses of a frame's players, as the gather Script packed them."""
    return [CameraPose(slot, np.array(points, np.float32).reshape(NUM_KEYPOINTS, 3), crop_box(x, y, width, height))
            for slot, _, x, y, width, height, *points in struct.iter_unpack(POSE_FORMAT, data)]


class PoseGatherReceiver:
    """The host's end of the gathered poses: each frame's players' points and crops in the models' frame, with the
    frame's capture time, to `emit`. They are numbered as their frame, so a number skipped is a frame without poses,
    counted into `drops`; a frame before it whose poses never came (`LostPoses`, told of each video frame by `video`)
    goes out first, with the last players missing."""

    def __init__(self, cam_id: int, drops: DropWarning, emit: PoseEmit) -> None:
        self.cam_id: int = cam_id
        self.drops: DropWarning = drops
        self._emit: PoseEmit = emit
        self._clock_offset: float = 0.0
        self.lost_poses: LostPoses = LostPoses()
        self._gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} poses')

    def open(self, clock_offset: float) -> None:
        """A new pipeline, stamped through the device's `clock_offset`: no frame noted, its messages counted from its
        first."""
        self._clock_offset = clock_offset
        self.lost_poses.clear()
        self._gaps = SequenceGaps(f'cam {self.cam_id} poses')

    def video(self, timestamp: float) -> None:
        """A video frame captured at `timestamp` was handed over."""
        self.lost_poses.note(timestamp)

    def poses(self, name: str, msg: dai.Buffer) -> None:
        """The pose queue's callback."""
        arrival: float = time.perf_counter()
        self.drops.add(self._gaps.count(msg.getSequenceNum()))
        self.drops.warn(arrival)
        timestamp: float = capture_time(msg, self._clock_offset)
        poses: list[CameraPose] = unpack_poses(bytes(msg.getData()))
        for lost_time, missing in self.lost_poses.before(timestamp, poses):
            self._emit(missing, lost_time)
        self._emit(poses, timestamp)
