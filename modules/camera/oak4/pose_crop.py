"""The two-model chain's crop of each player, as the PC's crop step cuts it: the box enlarged and filled out to the pose
model's aspect with picture, made on the device by a `Script` and an `ImageManip` (OAK4.md, pose chains)."""

import inspect
from datetime import timedelta
from pathlib import Path

import depthai as dai

from ..oak_device import TRACKER_PERSON_LABEL

from .models import nn_frame_type, POSE_CROP_PADDING

FRAMES: str = 'frame'                   # the Sync's and the Script's names
DETECTIONS: str = 'detections'
SYNCED: str = 'synced'
CROP_FRAMES: str = 'crop_frames'
CROP_CONFIGS: str = 'crop_configs'

SYNC_THRESHOLD: timedelta = timedelta(milliseconds=10)      # a frame and its detections carry one stamp


def crop_rectangle(x0, y0, x1, y1, frame_width, frame_height, crop_width, crop_height, padding):
    """The crop of a normalized box in a frame, px: (center x, center y, width, height), the box times 1 + `padding`
    about its center, grown on one side to the aspect of `crop_width` x `crop_height`. It runs on the device too, so it
    is plain arithmetic."""
    width = (x1 - x0) * frame_width * (1.0 + padding)
    height = (y1 - y0) * frame_height * (1.0 + padding)
    scale = max(width / crop_width, height / crop_height)
    return (x0 + x1) / 2.0 * frame_width, (y0 + y1) / 2.0 * frame_height, crop_width * scale, crop_height * scale


def crop_script(width: int, height: int, frame_type: dai.ImgFrame.Type) -> str:
    """The Script's source: for each player of a synced pair the frame and the config that crops it, stamped and
    numbered as the detections, which the crop's reader matches it by."""
    return f"""
{inspect.getsource(crop_rectangle)}

try:
    while True:
        pair = node.inputs['{SYNCED}'].get()
        frame = pair['{FRAMES}']
        found = pair['{DETECTIONS}']
        for box in found.detections:
            if box.label != {TRACKER_PERSON_LABEL}:
                continue
            x, y, w, h = crop_rectangle(box.xmin, box.ymin, box.xmax, box.ymax, frame.getWidth(), frame.getHeight(),
                                        {width}, {height}, {POSE_CROP_PADDING})
            config = ImageManipConfig()
            config.addCropRotatedRect(RotatedRect(Point2f(x, y, False), Size2f(w, h, False), 0.0), False)
            config.setOutputSize({width}, {height}, ImageManipConfig.ResizeMode.STRETCH)
            config.setBackgroundColor(0, 0, 0)
            config.setFrameType(ImgFrame.Type.{frame_type.name})
            config.setTimestamp(found.getTimestamp())
            config.setTimestampDevice(found.getTimestampDevice())
            config.setSequenceNum(found.getSequenceNum())
            node.outputs['{CROP_CONFIGS}'].send(config)
            node.outputs['{CROP_FRAMES}'].send(frame)
except Exception as e:
    node.error(str(e))
"""


def add_pose_crop(pipeline: dai.Pipeline, frames: dai.Node.Output, detections: dai.Node.Output,
                  archive_path: Path) -> dai.Node.Output:
    """The crops of the detected players, at the input size and type of the model at `archive_path`."""
    archive = dai.NNArchive(archive_path)
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError(f'{archive_path.name} names no input size')
    sync: dai.node.Sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(SYNC_THRESHOLD)
    sync.setSyncAttempts(-1)
    frames.link(sync.inputs[FRAMES])
    detections.link(sync.inputs[DETECTIONS])
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(crop_script(*size, nn_frame_type(archive)))
    sync.out.link(script.inputs[SYNCED])
    manip: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    manip.setMaxOutputFrameSize(size[0] * size[1] * 3)
    manip.inputConfig.setWaitForMessage(True)           # one config a crop
    script.outputs[CROP_CONFIGS].link(manip.inputConfig)
    script.outputs[CROP_FRAMES].link(manip.inputImage)
    return manip.out
