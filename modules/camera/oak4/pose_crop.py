"""The two-model chain's crop of each player, as the PC's crop step cuts it: the tracker's last box enlarged and filled
out to the pose model's aspect with picture, made on the device by a `Script` and an `ImageManip` (OAK4.md, pose
chains)."""

import inspect
from dataclasses import dataclass
from pathlib import Path

import depthai as dai

from .models import nn_frame_type, POSE_CROP_PADDING

CROP_FORMAT: str = '<i4f'               # a crop in the frame's list: its player's id, its center and size, normalized to the frame

FRAMES: str = 'frame'                   # the Script's names
TRACKLETS: str = 'tracklets'
CROPS: str = 'crops'
CROP_FRAMES: str = 'crop_frames'
CROP_CONFIGS: str = 'crop_configs'


@dataclass
class PoseCropNodes:
    """The crop's ends in the pipeline: the crops' pictures, and one message a frame that lists its crops."""
    pictures: dai.Node.Output
    crops: dai.Node.Output


def crop_rectangle(x0, y0, x1, y1, frame_width, frame_height, crop_width, crop_height, padding):
    """The crop of a normalized box in a frame, px: (center x, center y, width, height), the box times 1 + `padding`
    about its center, grown on one side to the aspect of `crop_width` x `crop_height`. It runs on the device too, so it
    is plain arithmetic."""
    width = (x1 - x0) * frame_width * (1.0 + padding)
    height = (y1 - y0) * frame_height * (1.0 + padding)
    scale = max(width / crop_width, height / crop_height)
    return (x0 + x1) / 2.0 * frame_width, (y0 + y1) / 2.0 * frame_height, crop_width * scale, crop_height * scale


def crop_script(width: int, height: int, frame_type: dai.ImgFrame.Type) -> str:
    """The Script's source: for each frame a list of crops, one for each player of the last tracklets, without a wait for
    that frame's own, stamped and numbered as the frame, and for each crop the frame and the config that cuts it."""
    return f"""
import struct

{inspect.getsource(crop_rectangle)}

try:
    tracklets = []
    while True:
        frame = node.inputs['{FRAMES}'].get()
        newest = node.inputs['{TRACKLETS}'].tryGet()
        if newest is not None:
            tracklets = newest.tracklets
        frame_width, frame_height = frame.getWidth(), frame.getHeight()
        packed = b''
        configs = []
        for tracklet in tracklets:
            if tracklet.status not in (Tracklet.TrackingStatus.NEW, Tracklet.TrackingStatus.TRACKED):
                continue
            box = tracklet.srcImgDetection
            x, y, w, h = crop_rectangle(box.xmin, box.ymin, box.xmax, box.ymax, frame_width, frame_height,
                                        {width}, {height}, {POSE_CROP_PADDING})
            config = ImageManipConfig()
            config.addCropRotatedRect(RotatedRect(Point2f(x, y, False), Size2f(w, h, False), 0.0), False)
            config.setOutputSize({width}, {height}, ImageManipConfig.ResizeMode.STRETCH)
            config.setBackgroundColor(0, 0, 0)
            config.setFrameType(ImgFrame.Type.{frame_type.name})
            configs.append(config)
            packed += struct.pack('{CROP_FORMAT}', tracklet.id, x / frame_width, y / frame_height,
                                  w / frame_width, h / frame_height)
        crops = Buffer()
        crops.setData(packed)
        crops.setTimestamp(frame.getTimestamp())
        crops.setTimestampDevice(frame.getTimestampDevice())
        crops.setSequenceNum(frame.getSequenceNum())
        node.outputs['{CROPS}'].send(crops)
        for config in configs:
            node.outputs['{CROP_CONFIGS}'].send(config)
            node.outputs['{CROP_FRAMES}'].send(frame)
except Exception as e:
    node.error(str(e))
"""


def add_pose_crop(pipeline: dai.Pipeline, frames: dai.Node.Output, tracklets: dai.Node.Output,
                  archive_path: Path) -> PoseCropNodes:
    """The crops of the tracked players, at the input size and type of the model at `archive_path`."""
    archive = dai.NNArchive(archive_path)
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError(f'{archive_path.name} names no input size')
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(crop_script(*size, nn_frame_type(archive)))
    for name, output in ((FRAMES, frames), (TRACKLETS, tracklets)):     # the newest of each
        script.inputs[name].setBlocking(False)
        script.inputs[name].setMaxSize(1)
        output.link(script.inputs[name])
    manip: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    manip.setMaxOutputFrameSize(size[0] * size[1] * 3)
    manip.inputConfig.setWaitForMessage(True)           # one config a crop
    for each in (manip.inputConfig, manip.inputImage):  # none dropped without the other
        each.setBlocking(True)
    script.outputs[CROP_CONFIGS].link(manip.inputConfig)
    script.outputs[CROP_FRAMES].link(manip.inputImage)
    return PoseCropNodes(manip.out, script.outputs[CROPS])
