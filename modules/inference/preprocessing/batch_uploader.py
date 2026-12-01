"""The batch uploader: a moment's frames of several cameras onto the GPU as one batch, for cameras that are
synced first.

`submit_set` takes the set the frames' `CameraSync` formed, each camera's color frame of one moment by `cam_id`, and
returns: sets wait whole for this one's own thread (`utils.Stage`), at most `WAITING`; beyond that the oldest set is
dropped whole and counted (`dropped`), so a frame never leaves its set, and its snapshot goes on in its place with each
image None. The thread uploads a set with `ImageUpload`, as one stack when its frames
share a size (one copy, one round of kernels), and hands on each image to the image callbacks (`GpuImage`) and the
set to the snapshot callbacks (`ImageSnapshot`: the set's images, their capture times, the event recorded after
them), at once, for the readers in the package, which wait on the event on their own streams; then the set's
capture times to the capture callbacks; then, only when a finished callback is registered, it waits for its stream
and hands each image on written, for the readers outside the package.

The cameras' tracklets come here too (`submit_tracklets`): those marked straight pass, the others
this thread straightens and mirrors as the frame they were found in, whose reprojection and mirror `submit_set`
notes by capture time (`TrackletStraightening`), and hands on in the order they came; before their camera's first frame
they go on empty, counted in `dropped`. No depth: it does not go through it."""

import logging
import time
from collections.abc import Hashable

import torch

from modules.camera import CameraFrame, CameraTracklets, CameraTrackletCallback
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, DropWarning, PerformanceTimer, Stage

from .image_upload import ImageUpload, straight_size
from .source import GpuImage, GpuImageCallback, ImageDict, ImageSnapshot, ImageSnapshotCallback
from .tracklet_straightening import TrackletStraightening, emptied

logger = logging.getLogger(__name__)

WAITING: int = 2        # sets waiting for this thread, and tracklet messages per camera; beyond that the oldest is dropped and counted

_Set = tuple[dict[int, CameraFrame], float]     # a set with the moment it was queued
_Item = tuple[dict[int, CameraFrame] | CameraTracklets, float]     # a set or a tracklet message, with the moment it was queued


def _key(item: _Item) -> Hashable:
    """The sets one room; each camera's tracklet messages their own."""
    value = item[0]
    return ('tracklets', value.cam_id) if isinstance(value, CameraTracklets) else 'sets'


class BatchUploaderSettings(BaseSettings):
    """The batch uploader's monitor."""
    dropped: Field[int] = Field(0, access=Field.READ, description="Camera sets and tracklet messages dropped: the queue full, failed, or tracklets before a frame")


class BatchUploader:
    """See the module docstring."""

    def __init__(self, settings: BatchUploaderSettings) -> None:
        self.settings: BatchUploaderSettings = settings
        self._image_upload: ImageUpload = ImageUpload()
        self._stream: torch.cuda.Stream = torch.cuda.Stream()
        self._stage: Stage[_Item] = Stage('BatchUploader', job=self._run, drop=self._dropped, key=_key, size=WAITING,
                                           on_dropped=self._count_dropped)
        self._set_wait: PerformanceTimer = PerformanceTimer(name="Wait upload set")
        self._tracklet_wait: PerformanceTimer = PerformanceTimer(name="Wait upload tracklets")
        self._straightening: TrackletStraightening = TrackletStraightening()
        self._early: int = 0        # tracklet messages that came before their camera's first frame, not straight
        self._early_warning: DropWarning = DropWarning('BatchUploader', 'tracklets before a frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name="BatchUploader tracklet")
        self._timer: PerformanceTimer = PerformanceTimer(name="GPU Set Upload", sample_count=200, report_interval=100,
                                                         color="green", omit_init=25)
        self._image_callbacks: Broadcast[[GpuImage]] = Broadcast(name="BatchUploader image")
        self._snapshot_callbacks: Broadcast[[ImageSnapshot]] = Broadcast(name="BatchUploader snapshot")
        self._finished_image_callbacks: Broadcast[[GpuImage]] = Broadcast(name="BatchUploader finished image")
        self._finish_timer: PerformanceTimer = PerformanceTimer(name="Wait upload finished")

    def add_gpu_image_callback(self, callback: GpuImageCallback) -> None:
        """Every uploaded image, with its capture time and the event that says it is written, on this thread."""
        self._image_callbacks.add_callback(callback)

    def add_snapshot_callback(self, callback: ImageSnapshotCallback) -> None:
        """Every uploaded set as an `ImageSnapshot`, on this thread, after the image callbacks."""
        self._snapshot_callbacks.add_callback(callback)


    def add_finished_gpu_image_callback(self, callback: GpuImageCallback) -> None:
        """Every uploaded image, written, on this thread, last."""
        self._finished_image_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        """The cameras' tracklets, straightened and mirrored as the images are, on this thread."""
        self._tracklet_callbacks.add_callback(callback)

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        """The thread ends; the sets still waiting are let go and logged."""
        self._stage.stop()

    def _run(self, item: _Item) -> None:
        value, queued = item
        if isinstance(value, CameraTracklets):
            self._tracklet_wait.add_time((time.perf_counter() - queued) * 1000.0, report=False)
            straight: CameraTracklets | None = self._straightening.straightened(value)
            if straight is None:                        # its camera has no frames yet
                self._early += 1
                self._early_warning.add()
                self._early_warning.warn(time.perf_counter())
                self._count_dropped(self._stage.dropped)
                straight = emptied(value)
            self._tracklet_callbacks(straight)
            return
        self._set_wait.add_time((time.perf_counter() - queued) * 1000.0, report=False)
        self._upload(value)

    def _count_dropped(self, total: int) -> None:
        self.settings.dropped = total + self._early

    def _dropped(self, item: _Item) -> None:
        """A dropped set: its snapshot with each image None, in its place; a dropped tracklet message: an empty one,
        as no players seen."""
        frames, _ = item
        if isinstance(frames, CameraTracklets):
            self._tracklet_callbacks(emptied(frames))
            return
        self._snapshot_callbacks(({cam_id: None for cam_id in frames}, {cam_id: frame.timestamp for cam_id, frame in frames.items()}, None))

    # ── Input: queues and returns ─────────────────────────────────────

    def submit_set(self, frames: dict[int, CameraFrame]) -> None:
        """A moment's color frames by `cam_id` (the frames' `CameraSync`'s set callback): queued whole, the oldest set
        dropped whole beyond `WAITING`."""
        for frame in frames.values():
            self._straightening.note(frame)
        self._stage.submit((dict(frames), time.perf_counter()))

    def submit_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet callback, on its thread: queues the message and returns."""
        self._stage.submit((cam_tracklets, time.perf_counter()))

    # ── The upload, on this thread ────────────────────────────────────

    def _upload(self, frames: dict[int, CameraFrame]) -> None:
        start: float = time.perf_counter()
        # One stack per size, layout and straight size: the four cameras of a rig make one
        stacks: dict[tuple, list[CameraFrame]] = {}
        for frame in frames.values():
            stacks.setdefault((frame.image.shape, frame.image.dtype, frame.nv12, straight_size(frame)), []).append(frame)
        images: ImageDict = {}
        ready: torch.cuda.Event | None = None
        for stack in stacks.values():
            uploaded, ready = self._image_upload.upload(stack, self._stream)
            for frame, image in zip(stack, uploaded):
                images[frame.cam_id] = image
        assert ready is not None        # recorded after the last stack, so after every image of the set
        self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

        timestamps: dict[int, float] = {cam_id: frame.timestamp for cam_id, frame in frames.items()}
        snapshot: ImageSnapshot = ({cam_id: image for cam_id, image in images.items()}, timestamps, ready)
        gpu_images: list[GpuImage] = [GpuImage(cam_id, timestamps[cam_id], image, ready, frames[cam_id])
                                      for cam_id, image in images.items()]
        for gpu_image in gpu_images:
            self._image_callbacks(gpu_image)
        self._snapshot_callbacks(snapshot)
        if not self._finished_image_callbacks:
            return
        finish_start: float = time.perf_counter()
        try:
            self._stream.synchronize()
        except Exception:       # the set is handed on already; its images are not finished
            logger.exception("BatchUploader: the wait for its stream failed")
            return
        self._finish_timer.add_time((time.perf_counter() - finish_start) * 1000.0, report=False)
        for gpu_image in gpu_images:
            self._finished_image_callbacks(gpu_image)
