"""The two-model chain's gather of one frame's poses: the crops cut of it (`add_pose_crop`) and the pose model's output of
each, as one message made on the device by a `Script` (OAK4.md, pose chains)."""

import struct

import depthai as dai

from .crop import CROP_FORMAT

CROPS: str = 'crops'                    # the Script's inputs, and the crops' name in the message it sends
POSES: str = 'poses'
GATHERED: str = 'gathered'

GATHER_SCRIPT: str = f"""
try:
    while True:
        crops = node.inputs['{CROPS}'].get()
        group = MessageGroup()
        group['{CROPS}'] = crops
        for index in range(len(crops.getData()) // {struct.calcsize(CROP_FORMAT)}):
            group[str(index)] = node.inputs['{POSES}'].get()
        node.outputs['{GATHERED}'].send(group)
except Exception as e:
    node.error(str(e))
"""


def add_pose_gather(pipeline: dai.Pipeline, crops: dai.Node.Output, poses: dai.Node.Output) -> dai.Node.Output:
    """One message group a frame: its crops (`CROPS`) and their poses, named by their place among them, as the pose model
    gives its outputs in the order of the crops."""
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(GATHER_SCRIPT)
    for name, output in ((CROPS, crops), (POSES, poses)):       # none dropped without the other
        script.inputs[name].setBlocking(True)
        output.link(script.inputs[name])
    return script.outputs[GATHERED]
