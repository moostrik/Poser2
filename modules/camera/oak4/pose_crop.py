"""The two-model chain's crop of each player, as the PC's crop step cuts it: the tracker's last box, or a lost player's
pose box, enlarged and filled out to the pose model's aspect with picture, made on the device by a `Script` and an
`ImageManip`. The Script picks the players with the tracker's picker (OAK4.md, pose chains)."""

import inspect
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import depthai as dai

from modules.pose import NUM_KEYPOINTS, pose_box
from modules.settings import Field
from modules.tracker import PerCamTrackerSettings, expired_slots, first_stamps, pick_players, player_gates, player_slots
from modules.utils import Rect

from .. import CameraCrop
from .models import nn_frame_type

CROPS_FORMAT: str = '<?'                # the head of a frame's list: whether its crops are cut
CROP_FORMAT: str = '<ii4f'              # a player in the list: the slot, the device id, and the crop's center and size, normalized to the frame
POSE_FORMAT: str = f'<ii?{NUM_KEYPOINTS * 3}f'  # a player's gathered pose: the slot, the device id, whether the crop was cut, and the points
SETTINGS_FORMAT: str = '<8di'          # the picker's gates, the stay timeout (s), the crop's padding and the frames from one cut to the next

FRAMES: str = 'frame'                   # the Script's names
TRACKLETS: str = 'tracklets'
SETTINGS: str = 'settings'
LAST_POSES: str = 'last_poses'
CROPS: str = 'crops'
CROP_FRAMES: str = 'crop_frames'
CROP_CONFIGS: str = 'crop_configs'

TRACKLETS_WAITING: int = 8              # tracklet messages kept for the next frame: the picker needs each, a frame takes the newest
POSES_WAITING: int = 4                  # gathered messages kept for the next frame, which takes each player's newest


class CropSettings(Protocol):
    """The pose crop's settings, the app's one set for the camera's crops and the PC's: the margin around the box (a
    fraction of it) and the frames from one cut to the next."""
    padding:  Field[float]
    interval: Field[int]

    @property
    def fields(self) -> dict[str, Field]: ...

    def bind(self, field: Field, callback: Callable[[Any], None]) -> None: ...

    def unbind(self, field: Field, callback: Callable[[Any], None]) -> None: ...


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


def pack_settings(tracker: PerCamTrackerSettings, crop: CropSettings) -> bytes:
    """The picker's gates, the stay timeout and the crop's settings, as the crop Script takes them."""
    return struct.pack(SETTINGS_FORMAT, *player_gates(tracker), tracker.stay.timeout, crop.padding, crop.interval)


def unpack_crops(data: bytes) -> tuple[bool, list[CameraCrop]]:
    """Whether a frame's crops are cut, and its players' crops as the crop Script packed them, without a box where they
    are not."""
    cut, = struct.unpack_from(CROPS_FORMAT, data)
    return cut, [CameraCrop(slot, device_id, Rect(x - width / 2.0, y - height / 2.0, width, height) if cut else None)
                 for slot, device_id, x, y, width, height in struct.iter_unpack(CROP_FORMAT, data[struct.calcsize(CROPS_FORMAT):])]


def crop_script(width: int, height: int, frame_type: dai.ImgFrame.Type, cam_id: int, max_players: int) -> str:
    """The Script's source: for each frame a list of the players held since the last tracklets, without a wait for that
    frame's own, stamped and numbered as the frame; on every `interval`-th frame their crops, and for each the frame and
    the config that cuts it. A player found in the last tracklets is cut at the box found; a lost one at the box around
    the last pose's points, or without a pose at the last box found. It picks nobody before its first settings."""
    return f"""
import struct

{inspect.getsource(crop_rectangle)}

{inspect.getsource(pose_box)}

{inspect.getsource(player_slots)}

{inspect.getsource(first_stamps)}

{inspect.getsource(pick_players)}

{inspect.getsource(expired_slots)}

try:
    slots = player_slots({cam_id}, {max_players})
    stamps = {{}}       # each track's first stamp, by its device id
    gates = None
    interval = 1
    number = 0
    boxes = {{}}        # each held player by its slot: its device id, the last box found, and whether it is found now
    last_poses = {{}}   # each slot's last pose: its device id and its points
    while True:
        frame = node.inputs['{FRAMES}'].get()
        message = node.inputs['{SETTINGS}'].tryGet()
        if message is not None:
            *gates, timeout, padding, interval = struct.unpack('{SETTINGS_FORMAT}', bytes(message.getData()))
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
            for slot, device_id, posed, *points in struct.iter_unpack('{POSE_FORMAT}', bytes(message.getData())):
                if posed:
                    last_poses[slot] = device_id, list(zip(points[0::3], points[1::3], points[2::3]))
            message = node.inputs['{LAST_POSES}'].tryGet()
        cut = number % interval == 0
        number += 1
        frame_width, frame_height = frame.getWidth(), frame.getHeight()
        packed = struct.pack('{CROPS_FORMAT}', cut)
        configs = []
        for slot, (device_id, box, found_now) in sorted(boxes.items()):
            if not cut:
                packed += struct.pack('{CROP_FORMAT}', slot, device_id, 0.0, 0.0, 0.0, 0.0)
                continue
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
                  archive_path: Path, cam_id: int, max_players: int) -> PoseCropNodes:
    """The crops of the picked players, at the input size and type of the model at `archive_path`."""
    archive = dai.NNArchive(archive_path)
    size: tuple[int, int] | None = archive.getInputSize()
    if size is None:
        raise ValueError(f'{archive_path.name} names no input size')
    script: dai.node.Script = pipeline.create(dai.node.Script)
    script.setScript(crop_script(*size, nn_frame_type(archive), cam_id, max_players))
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
