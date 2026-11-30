"""The two-model chain's gather of one frame's poses: the points the pose model found in each crop cut of it
(`add_pose_crop`), put into the frame, as one message made on the device by a `Script` (OAK4.md, pose chains)."""

import inspect
import struct

import depthai as dai
import numpy as np

from modules.pose import NUM_KEYPOINTS

from .models import KEYPOINTS_OUTPUT
from .pose_crop import CROP_FORMAT, CROPS

POSES: str = 'poses'                    # the Script's other input
GATHERED: str = 'gathered'              # and its output
POSE_FORMAT: str = f'<i{NUM_KEYPOINTS * 3}f'    # a player's id and its points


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
        for _, device_id, x, y, width, height in struct.iter_unpack('{CROP_FORMAT}', bytes(crops.getData())):
            points = node.inputs['{POSES}'].get().getTensor('{KEYPOINTS_OUTPUT}', True).ravel().tolist()
            packed += struct.pack('{POSE_FORMAT}', device_id, *keypoints_in_frame(points, x, y, width, height))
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
    """One message a frame, stamped and numbered as it: its players' ids and points (`unpack_poses`), as the pose model
    gives its outputs in the order of the crops."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(GATHER_SCRIPT)
    for name, output in ((CROPS, crops), (POSES, poses)):       # none dropped without the other
        script.inputs[name].setBlocking(True)
        output.link(script.inputs[name])
    return script.outputs[GATHERED]


def unpack_poses(data: bytes) -> dict[int, np.ndarray]:
    """The keypoints of a frame's players by their ids, as the gather Script packed them and as the contract carries them:
    (17, 3) float32, x and y normalized to the frame, and the score."""
    return {track_id: np.array(points, np.float32).reshape(NUM_KEYPOINTS, 3)
            for track_id, *points in struct.iter_unpack(POSE_FORMAT, data)}
