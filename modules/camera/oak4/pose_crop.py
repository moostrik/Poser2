"""The two-model chain's crop of each player, as the PC's crop step cuts it: the tracker's last box, or a lost player's
pose box, enlarged and filled out to the pose model's aspect with picture, made on the device by a `Script` and an
`ImageManip`. The Script picks the players with the tracker's picker (OAK4.md, pose chains)."""

import inspect
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import depthai as dai

from modules.pose import NUM_KEYPOINTS, pose_box
from modules.settings import BaseSettings, Field, Group
from modules.utils import Rect

from .. import LOST_TIME, CameraCrop
from .models import nn_frame_type

CROP_FORMAT: str = '<ii4f'              # a player in the list: the slot, the device id, and the crop's center and size, normalized to the frame
POSE_FORMAT: str = f'{CROP_FORMAT}{NUM_KEYPOINTS * 3}f'     # a player's gathered pose: its crop as in the list, and the points
SETTINGS_FORMAT: str = '<8d'           # the picker's gates, the stay timeout (s) and the crop's padding

FRAMES: str = 'frame'                   # the Script's names
TRACKLETS: str = 'tracklets'
SETTINGS: str = 'settings'
LAST_POSES: str = 'last_poses'
CROPS: str = 'crops'
CROP_FRAMES: str = 'crop_frames'
CROP_CONFIGS: str = 'crop_configs'

TRACKLETS_WAITING: int = 8              # tracklet messages kept for the next frame: the picker needs each, a frame takes the newest
POSES_WAITING: int = 4                  # gathered messages kept for the next frame, which takes each player's newest


class CameraEnterSettings(BaseSettings):
    """What a track needs to become a player."""
    delay:  Field[float] = Field(0.06, min=0.0, max=0.5, step=0.01,
                                 description="Time from a track's first detection until it can become a player (s)")
    center: Field[float] = Field(0.15, min=0.0, max=1.0, step=0.05,
                                 description="Largest offset of a new player's box center from the frame center (fraction of width)")
    height: Field[float] = Field(0.5,  min=0.0, max=1.0, step=0.05,
                                 description="Minimum box height of a new player (fraction of frame)")
    bottom: Field[float] = Field(0.2,  min=0.0, max=1.0, step=0.05,
                                 description="Largest gap from a new player's box bottom to the frame's bottom (fraction of frame)")


class CameraStaySettings(BaseSettings):
    """What a player needs to stay one, looser than to become one."""
    center:  Field[float] = Field(0.3,  min=0.0, max=1.0, step=0.05,
                                  description="Largest offset of a tracked player's box center from the frame center (fraction of width)")
    height:  Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05,
                                  description="Minimum box height of a tracked player (fraction of frame)")
    timeout: Field[float] = Field(LOST_TIME, min=1.0, max=LOST_TIME, step=0.1,
                                  description="Seconds a player is remembered after their last detection")


class CameraPoseCropSettings(BaseSettings):
    """The camera's pose crop: the picker's gates, a hysteresis (strict to become a player, looser to stay one), and the
    margin around each player's box."""
    padding: Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05,
                                  description="Margin added around the box before cropping (fraction of the box)")
    enter: Group[CameraEnterSettings] = Group(CameraEnterSettings, description="What a track needs to become a player")
    stay:  Group[CameraStaySettings]  = Group(CameraStaySettings, description="What a player needs to stay one")


class PickerFunctions(NamedTuple):
    """The picker the crop Script runs, embedded by its source and called by these names: the app hands in the
    tracker's."""
    player_slots: Callable[..., Any]
    first_stamps: Callable[..., Any]
    pick_players: Callable[..., Any]
    expired_slots: Callable[..., Any]


@dataclass
class PoseCropNodes:
    """The crop's ends in the pipeline: the crops' pictures, one message a frame that lists its players and their crops,
    the input of the picker's and the crop's settings, and that of the poses gathered, for a lost player's pose box."""
    pictures: dai.Node.Output
    crops: dai.Node.Output
    settings: dai.Node.Input
    last_poses: dai.Node.Input


def crop_rectangle(x0, y0, x1, y1, frame_width, frame_height, crop_width, crop_height, padding):
    """The crop of a normalized box in a frame, px: (center x, center y, width, height), the box times 1 + `padding`
    about its center, grown on one side to the aspect of `crop_width` x `crop_height`. It runs on the device too, so it
    is plain arithmetic."""
    width = (x1 - x0) * frame_width * (1.0 + padding)
    height = (y1 - y0) * frame_height * (1.0 + padding)
    scale = max(width / crop_width, height / crop_height)
    return (x0 + x1) / 2.0 * frame_width, (y0 + y1) / 2.0 * frame_height, crop_width * scale, crop_height * scale


def pack_settings(settings: CameraPoseCropSettings) -> bytes:
    """The picker's gates, the stay timeout and the crop's padding, as the crop Script takes them: the gates in the
    order the picker takes them."""
    enter, stay = settings.enter, settings.stay
    return struct.pack(SETTINGS_FORMAT, enter.delay, enter.center, enter.height, enter.bottom, stay.center, stay.height,
                       stay.timeout, settings.padding)


def picker_source(picker: PickerFunctions) -> str:
    """The picker's functions' source, each under the name the Script calls it by."""
    for name, function in picker._asdict().items():
        if function.__name__ != name:
            raise ValueError(f'the crop Script calls {name}, not {function.__name__}')
    return '\n\n'.join(inspect.getsource(function) for function in picker)


def crop_box(x: float, y: float, width: float, height: float) -> Rect:
    """The box of a crop's center and size."""
    return Rect(x - width / 2.0, y - height / 2.0, width, height)


def unpack_crops(data: bytes) -> list[CameraCrop]:
    """A frame's players' crops as the crop Script packed them."""
    return [CameraCrop(slot, device_id, crop_box(x, y, width, height))
            for slot, device_id, x, y, width, height in struct.iter_unpack(CROP_FORMAT, data)]


def crop_script(width: int, height: int, frame_type: dai.ImgFrame.Type, cam_id: int, max_players: int,
                picker: PickerFunctions) -> str:
    """The Script's source: for each frame a list of the players held since the last tracklets, without a wait for that
    frame's own, stamped and numbered as the frame, their crops, and for each the frame and the config that cuts it. A player found in the last tracklets is cut at the box found; a lost one at the box around
    the last pose's points, or without a pose at the last box found. It picks nobody before its first settings."""
    return f"""
import struct

{inspect.getsource(crop_rectangle)}

{inspect.getsource(pose_box)}

{picker_source(picker)}

try:
    slots = player_slots({cam_id}, {max_players})
    stamps = {{}}       # each track's first stamp, by its device id
    gates = None
    boxes = {{}}        # each held player by its slot: its device id, the last box found, and whether it is found now
    last_poses = {{}}   # each slot's last pose: its device id and its points
    while True:
        frame = node.inputs['{FRAMES}'].get()
        message = node.inputs['{SETTINGS}'].tryGet()
        if message is not None:
            *gates, timeout, padding = struct.unpack('{SETTINGS_FORMAT}', bytes(message.getData()))
        message = node.inputs['{TRACKLETS}'].tryGet()
        while message is not None:
            now = message.getTimestamp().total_seconds()
            tracks = [(t.id, t.age, t.status in (Tracklet.TrackingStatus.NEW, Tracklet.TrackingStatus.TRACKED),
                       t.status == Tracklet.TrackingStatus.REMOVED, t.roi.x, t.roi.y, t.roi.width, t.roi.height)
                      for t in message.tracklets]
            stamps = first_stamps(stamps, tracks, now)
            if gates is not None:
                detections = {{t.id: t.srcImgDetection for t in message.tracklets}}
                slots, found = pick_players(slots, tracks, stamps, gates, now)
                for slot in expired_slots(slots, now, timeout):
                    slots[slot] = None
                for slot, held in slots.items():
                    if held is None:
                        boxes.pop(slot, None)
                    elif slot in found:
                        box = detections[held[0]]
                        boxes[slot] = held[0], (box.xmin, box.ymin, box.xmax, box.ymax), True
                    else:
                        boxes[slot] = *boxes[slot][:2], False
            message = node.inputs['{TRACKLETS}'].tryGet()
        message = node.inputs['{LAST_POSES}'].tryGet()
        while message is not None:
            for slot, device_id, _, _, _, _, *points in struct.iter_unpack('{POSE_FORMAT}', bytes(message.getData())):
                last_poses[slot] = device_id, list(zip(points[0::3], points[1::3], points[2::3]))
            message = node.inputs['{LAST_POSES}'].tryGet()
        frame_width, frame_height = frame.getWidth(), frame.getHeight()
        packed = b''
        configs = []
        for slot, (device_id, box, found_now) in sorted(boxes.items()):
            posed_id, points = last_poses.get(slot, (None, None))
            if not found_now and posed_id == device_id:
                box = pose_box(points) or box
            x, y, w, h = crop_rectangle(*box, frame_width, frame_height, {width}, {height}, padding)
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
                  archive_path: Path, cam_id: int, max_players: int, picker: PickerFunctions) -> PoseCropNodes:
    """The crops of the picked players, at the input size and type of the model at `archive_path`."""
    archive = dai.NNArchive(archive_path)
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError(f'{archive_path.name} names no input size')
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(crop_script(*size, nn_frame_type(archive), cam_id, max_players, picker))
    for name, waiting in ((FRAMES, 1), (SETTINGS, 1), (TRACKLETS, TRACKLETS_WAITING), (LAST_POSES, POSES_WAITING)):     # the newest, none waited for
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
    return PoseCropNodes(manip.out, script.outputs[CROPS], script.inputs[SETTINGS], script.inputs[LAST_POSES])
