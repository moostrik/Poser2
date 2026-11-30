"""CameraCropJoin: a join, the pose crops the camera cut of a frame and the uploaded image of it, brought together so the
PC cuts its pose crops at the camera's boxes (INFERENCE.md, *The camera's poses*).

It takes the camera's crops (`submit_crops`), the uploader's snapshots (`submit_snapshot`) and the camera's frames
(`note_frame`), which say how the boxes are straightened as their image is. A frame's crops go on to the crop step as
poses whose box is the camera's, with the image, once that has come, or with the image None once a later one has, which
says it never comes: the camera has posed them all the same. Past `WAITING` the oldest go on without it, counted in
`dropped`. The submits queue for the join's own thread (`utils.Stage`), which does the rest.
"""

from collections import defaultdict, deque

from modules.camera import CameraCrops, CameraFrame, FrameType
from modules.pose import BBox, Frame, FrameDict
from modules.settings import BaseSettings, Field
from modules.utils import CaptureStream, DropWarning, Stage

from .crop_extractor import CropExtractor
from .source import ImageSnapshot
from .tracklet_straightening import TrackletStraightening

WAITING: int = 8        # frames whose crops wait for their image
KEPT: int = 8           # images kept per camera: the crops come around their image, a frame or two apart


class CameraCropJoinSettings(BaseSettings):
    """The join's monitor."""
    dropped: Field[int] = Field(0, access=Field.READ, description="The camera's crops handed on before their image came")


class CameraCropJoin:
    """See the module docstring."""

    def __init__(self, settings: CameraCropJoinSettings, crops: CropExtractor) -> None:
        self.settings: CameraCropJoinSettings = settings
        self._crops: CropExtractor = crops
        self._straightening: TrackletStraightening = TrackletStraightening()
        # On the join's thread: each camera's images by capture time, and the crops waiting, oldest first
        self._images: dict[int, CaptureStream[ImageSnapshot]] = defaultdict(lambda: CaptureStream(KEPT))
        self._waiting: deque[CameraCrops] = deque()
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
            self._waiting.append(item)
        else:
            images, timestamps, ready = item
            for cam_id, image in images.items():
                self._images[cam_id].add(timestamps[cam_id], ({cam_id: image}, {cam_id: timestamps[cam_id]}, ready))
        while self._waiting and (self._ready(self._waiting[0]) or len(self._waiting) > WAITING):
            self._hand_on(self._waiting.popleft())

    def _ready(self, cam_crops: CameraCrops) -> bool:
        """Whether the crops' image has come, or a later one."""
        return self._images[cam_crops.cam_id].keeps_up(cam_crops.timestamp)

    def _hand_on(self, cam_crops: CameraCrops) -> None:
        cam_id, timestamp = cam_crops.cam_id, cam_crops.timestamp
        if not self._ready(cam_crops):
            self.settings.dropped += 1
            self._drop_warning.add()
        snapshot: ImageSnapshot | None = self._images[cam_id].at(timestamp)
        poses: FrameDict = {each.track_id: Frame(each.track_id, cam_id, timestamp, {BBox: BBox.from_rect(each.box)})
                            for each in self._straightening.straightened_crops(cam_crops)}
        self._crops.process(poses, snapshot or ({cam_id: None}, {cam_id: timestamp}, None))
        self._drop_warning.warn(timestamp)          # paced by the crops' capture time
