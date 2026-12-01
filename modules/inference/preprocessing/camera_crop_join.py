"""CameraCropJoin: a join, the pose crops the camera cut of a frame and the uploaded image of it, brought together so the
PC cuts its pose crops at the camera's boxes (INFERENCE.md, *The camera's poses*).

It takes the camera's crops, a message a frame (`submit_crops`), the uploader's snapshots (`submit_snapshot`) and the
camera's frames (`note_frame`), which say how the boxes are straightened as their image is. Each camera is matched apart,
by capture time, and goes on to the crop step in the order of capture, the crops as poses whose box is the camera's:

- a frame's crops with its image once that has come, or with the image None once a later one has, which says it never
  comes: the camera has posed them all the same;
- an image whose crops never come, as a later frame's have: the players of the frame before, missing (their boxes NaN);
- nothing for a frame the camera does not pose;
- crops not marked straight of a camera without frames yet with nobody in them, counted in `dropped`.

Past `WAITING` the oldest crops go on without their image and the oldest image without its crops, counted in `dropped`;
what comes after its frame went on is let go. The submits queue for the join's own thread (`utils.Stage`), which does the
rest.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field

from modules.camera import CameraCrops, CameraFrame, FrameType
from modules.pose import BBox, Frame, FrameDict
from modules.settings import BaseSettings, Field
from modules.utils import DropWarning, Stage

from .crop_extractor import CropExtractor
from .source import ImageSnapshot
from .tracklet_straightening import TrackletStraightening, emptied

WAITING: int = 8        # frames whose crops wait for their image, or whose image waits for its crops


class CameraCropJoinSettings(BaseSettings):
    """The join's monitor."""
    dropped: Field[int] = Field(0, access=Field.READ, description="Frames handed on before the camera's crops, their image or its first frame came")


@dataclass
class _Camera:
    """One camera's items waiting, oldest first; the capture of the last frame gone on, and the players of the last one
    posed, None before the first."""
    crops: deque[CameraCrops] = field(default_factory=deque)
    images: deque[tuple[float, ImageSnapshot]] = field(default_factory=deque)
    last: float = float('-inf')
    players: list[int] | None = None


class CameraCropJoin:
    """See the module docstring."""

    def __init__(self, settings: CameraCropJoinSettings, crops: CropExtractor) -> None:
        self.settings: CameraCropJoinSettings = settings
        self._crops: CropExtractor = crops
        self._straightening: TrackletStraightening = TrackletStraightening()
        self._cameras: dict[int, _Camera] = defaultdict(_Camera)        # on the join's thread
        self._drop_warning: DropWarning = DropWarning('CameraCropJoin')
        self._stage: Stage[CameraCrops | ImageSnapshot] = Stage('CameraCropJoin', job=self._take, size=None)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def settle(self) -> None:
        """Return once every item submitted before is taken."""
        self._stage.settle()

    # ── Inputs ─────────────────────────────────────────────────────────

    def note_frame(self, frame: CameraFrame) -> None:
        """A camera frame callback, before the uploader's: how the frame is straightened."""
        if frame.kind == FrameType.VIDEO:
            self._straightening.note(frame)

    def submit_crops(self, cam_crops: CameraCrops) -> None:
        """The camera's pose crops of a frame (its crops callback)."""
        self._stage.submit(cam_crops)

    def submit_snapshot(self, snapshot: ImageSnapshot) -> None:
        """An uploaded image set (an uploader's snapshot callback)."""
        self._stage.submit(snapshot)

    # ── The join's thread ──────────────────────────────────────────────

    def _take(self, item: CameraCrops | ImageSnapshot) -> None:
        if isinstance(item, CameraCrops):
            camera: _Camera = self._cameras[item.cam_id]
            if item.timestamp > camera.last:
                camera.crops.append(item)
            self._match(item.cam_id, camera)
            return
        images, timestamps, ready = item
        for cam_id, image in images.items():
            camera = self._cameras[cam_id]
            if timestamps[cam_id] > camera.last:
                camera.images.append((timestamps[cam_id], ({cam_id: image}, {cam_id: timestamps[cam_id]}, ready)))
            self._match(cam_id, camera)

    def _match(self, cam_id: int, camera: _Camera) -> None:
        """Hand on every frame that waits for nothing more, and the oldest past the bound."""
        while camera.crops and camera.images:
            crops_time, image_time = camera.crops[0].timestamp, camera.images[0][0]
            if image_time < crops_time:
                self._without_crops(cam_id, camera)
            else:
                self._hand_on(camera, camera.images.popleft()[1] if image_time == crops_time else None)
        if len(camera.crops) > WAITING:
            self._count_dropped(camera.crops[0].timestamp)
            self._hand_on(camera, None)
        if len(camera.images) > WAITING:
            if camera.players is not None:              # a camera whose crops have come
                self._count_dropped(camera.images[0][0])
            self._without_crops(cam_id, camera)

    def _hand_on(self, camera: _Camera, snapshot: ImageSnapshot | None) -> None:
        """The oldest crops, with their image where it came."""
        cam_crops: CameraCrops = camera.crops.popleft()
        cam_id, timestamp = cam_crops.cam_id, cam_crops.timestamp
        camera.last = timestamp
        if not cam_crops.cut:
            return
        straight: CameraCrops | None = self._straightening.straightened(cam_crops)
        if straight is None:                        # its camera has no frames yet
            self._count_dropped(timestamp)
            straight = emptied(cam_crops)
        camera.players = [each.track_id for each in straight.crops]
        poses: FrameDict = {each.track_id: Frame(each.track_id, cam_id, timestamp, {BBox: BBox.from_rect(each.box)})
                            for each in straight.crops if each.box is not None}
        self._crops.process(poses, snapshot or ({cam_id: None}, {cam_id: timestamp}, None))

    def _without_crops(self, cam_id: int, camera: _Camera) -> None:
        """The oldest image, whose crops were dropped: the last players, missing; nothing before the first crops."""
        timestamp, snapshot = camera.images.popleft()
        camera.last = timestamp
        if camera.players is not None:
            self._crops.process({track_id: Frame(track_id, cam_id, timestamp) for track_id in camera.players}, snapshot)

    def _count_dropped(self, timestamp: float) -> None:
        self.settings.dropped += 1
        self._drop_warning.add()
        self._drop_warning.warn(timestamp)          # paced by the frames' capture time
