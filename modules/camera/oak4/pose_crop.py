"""The two-model chain's crop of each player, as the PC's crop step cuts it: the tracker's last box enlarged and filled
out to the pose model's aspect with picture, made on the device by a `Script` and an `ImageManip`. The Script picks the
players with the tracker's picker (OAK4.md, pose chains)."""

import inspect
import struct
from dataclasses import dataclass
from pathlib import Path

import depthai as dai

from modules.tracker import PerCamTrackerSettings, expired_slots, pick_players, player_gates, player_slots

from .models import nn_frame_type, POSE_CROP_PADDING

CROP_FORMAT: str = '<ii4f'              # a crop in the frame's list: its slot, its player's device id, its center and size, normalized to the frame
GATES_FORMAT: str = '<7d'               # the picker's gates and the lost timeout (s)

FRAMES: str = 'frame'                   # the Script's names
TRACKLETS: str = 'tracklets'
GATES: str = 'gates'
CROPS: str = 'crops'
CROP_FRAMES: str = 'crop_frames'
CROP_CONFIGS: str = 'crop_configs'

TRACKLETS_WAITING: int = 8              # tracklet messages kept for the next frame: the picker needs each, a frame takes the newest


@dataclass
class PoseCropNodes:
    """The crop's ends in the pipeline: the crops' pictures, one message a frame that lists its crops, and the input of
    the picker's gates."""
    pictures: dai.Node.Output
    crops: dai.Node.Output
    gates: dai.Node.Input


def crop_rectangle(x0, y0, x1, y1, frame_width, frame_height, crop_width, crop_height, padding):
    """The crop of a normalized box in a frame, px: (center x, center y, width, height), the box times 1 + `padding`
    about its center, grown on one side to the aspect of `crop_width` x `crop_height`. It runs on the device too, so it
    is plain arithmetic."""
    width = (x1 - x0) * frame_width * (1.0 + padding)
    height = (y1 - y0) * frame_height * (1.0 + padding)
    scale = max(width / crop_width, height / crop_height)
    return (x0 + x1) / 2.0 * frame_width, (y0 + y1) / 2.0 * frame_height, crop_width * scale, crop_height * scale


def pack_gates(settings: PerCamTrackerSettings) -> bytes:
    """The picker's gates and the lost timeout, as the crop Script takes them."""
    return struct.pack(GATES_FORMAT, *player_gates(settings), settings.lost_timeout)


def crop_script(width: int, height: int, frame_type: dai.ImgFrame.Type, cam_id: int, max_players: int) -> str:
    """The Script's source: for each frame a list of crops, one for each player picked of the last tracklets, without a
    wait for that frame's own, stamped and numbered as the frame, and for each crop the frame and the config that cuts
    it. It picks nobody before its first gates."""
    return f"""
import struct

{inspect.getsource(crop_rectangle)}

{inspect.getsource(player_slots)}

{inspect.getsource(pick_players)}

{inspect.getsource(expired_slots)}

try:
    slots = player_slots({cam_id}, {max_players})
    gates = None
    players = []
    while True:
        frame = node.inputs['{FRAMES}'].get()
        message = node.inputs['{GATES}'].tryGet()
        if message is not None:
            *gates, lost_timeout = struct.unpack('{GATES_FORMAT}', bytes(message.getData()))
        message = node.inputs['{TRACKLETS}'].tryGet()
        while message is not None:
            if gates is not None:
                now = message.getTimestamp().total_seconds()
                boxes = {{t.id: t.srcImgDetection for t in message.tracklets}}
                tracks = [(t.id, t.age, t.status in (Tracklet.TrackingStatus.NEW, Tracklet.TrackingStatus.TRACKED),
                           t.status == Tracklet.TrackingStatus.REMOVED, t.roi.x, t.roi.y, t.roi.width, t.roi.height)
                          for t in message.tracklets]
                slots, found = pick_players(slots, tracks, gates, now)
                for slot in expired_slots(slots, now, lost_timeout):
                    slots[slot] = None
                players = [(slot, track[0], boxes[track[0]]) for slot, track in found.items()]
            message = node.inputs['{TRACKLETS}'].tryGet()
        frame_width, frame_height = frame.getWidth(), frame.getHeight()
        packed = b''
        configs = []
        for slot, device_id, box in players:
            x, y, w, h = crop_rectangle(box.xmin, box.ymin, box.xmax, box.ymax, frame_width, frame_height,
                                        {width}, {height}, {POSE_CROP_PADDING})
            config = ImageManipConfig()
            config.addCropRotatedRect(RotatedRect(Point2f(x, y, False), Size2f(w, h, False), 0.0), False)
            config.setOutputSize({width}, {height}, ImageManipConfig.ResizeMode.STRETCH)
            config.setBackgroundColor(0, 0, 0)
            config.setFrameType(ImgFrame.Type.{frame_type.name})
            configs.append(config)
            packed += struct.pack('{CROP_FORMAT}', slot, device_id, x / frame_width, y / frame_height,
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
                  archive_path: Path, cam_id: int, max_players: int) -> PoseCropNodes:
    """The crops of the picked players, at the input size and type of the model at `archive_path`."""
    archive = dai.NNArchive(archive_path)
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError(f'{archive_path.name} names no input size')
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(crop_script(*size, nn_frame_type(archive), cam_id, max_players))
    for name, waiting in ((FRAMES, 1), (GATES, 1), (TRACKLETS, TRACKLETS_WAITING)):     # the newest, none waited for
        script.inputs[name].setBlocking(False)
        script.inputs[name].setMaxSize(waiting)
    frames.link(script.inputs[FRAMES])
    tracklets.link(script.inputs[TRACKLETS])
    manip: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    manip.setMaxOutputFrameSize(size[0] * size[1] * 3)
    manip.inputConfig.setWaitForMessage(True)           # one config a crop
    for each in (manip.inputConfig, manip.inputImage):  # none dropped without the other
        each.setBlocking(True)
    script.outputs[CROP_CONFIGS].link(manip.inputConfig)
    script.outputs[CROP_FRAMES].link(manip.inputImage)
    return PoseCropNodes(manip.out, script.outputs[CROPS], script.inputs[GATES])
