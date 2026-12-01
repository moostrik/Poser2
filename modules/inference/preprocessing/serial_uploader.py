"""The serial uploader: the camera's one hand-off, each frame onto the GPU on its own, the moment it
comes. The camera's thread queues its frames here and returns; this thread puts each on the GPU and hands it on, in
arrival order."""

import time
import logging

import numpy as np
import torch

from modules.camera import CameraFrame, CameraTracklets, DepthAlignment, FrameType, CameraTrackletCallback, \
    aligned_depth_size, depth_projection, straight_depth_size
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, DropWarning, PerformanceTimer, Stage
from .depth_align import DepthAligner
from .image_upload import ImageUpload
from .source import GpuDepth, GpuDepthCallback, GpuImage, GpuImageCallback, ImageSnapshot, ImageSnapshotCallback
from .tracklet_straightening import TrackletStraightening, emptied

logger = logging.getLogger(__name__)

QUEUED: int = 2             # frames of a kind waiting per camera; beyond that the oldest is dropped and counted
_Item = tuple[CameraFrame | CameraTracklets, float]     # a frame or a tracklet message, with the moment it was queued


def _key(item: _Item) -> tuple[int, FrameType] | str:
    """A frame's camera and kind, each with its own room; the tracklet messages one key."""
    value = item[0]
    return (value.cam_id, value.kind) if isinstance(value, CameraFrame) else 'tracklets'


class SerialUploaderSettings(BaseSettings):
    """How the serial uploader does its GPU work, and its monitor."""
    depth_kernels: Field[bool] = Field(True, description="Align the depth with CUDA kernels compiled at runtime; off, with torch ops as a CUDA graph")
    dropped:       Field[int]  = Field(0, access=Field.READ, description="Frames and tracklets dropped: queue full, failed, a depth without confidence, or tracklets before a frame")


class SerialUploader:
    """Takes the camera's frames on the camera's thread (`submit_frame`) and does all the rest on its own: the color
    goes to the GPU (`ImageUpload`, one frame), converted, straightened and flipped there, and is handed on as a
    `GpuImage` with the event that says it is written, and as an `ImageSnapshot` of one (the image, its capture
    time, the event) to the snapshot callbacks; the depth goes the same way, is turned into meters and
    moved onto the color's view (`DepthAligner`, by the camera's calibration, straightened and mirrored as the
    color), and is handed on as a `GpuDepth`. These go at once, for the readers in the package, which wait on the
    event on their own streams; then each color's capture time goes to the capture callbacks, and then, only when a
    finished callback is registered, this thread waits for its stream and hands the image or the depth on written,
    for the readers outside the package. Neither the camera's thread nor this one waits for the GPU otherwise. A frame
    waits for this thread (`utils.Stage`) in a queue of `QUEUED` per camera and kind; a frame that finds it full drops
    the oldest of its kind (`dropped`), so a thread that cannot keep up loses frames instead of falling behind, and the
    dropped frame goes on in its place through the same callbacks, its image or depth None (a color one as a snapshot,
    a depth as a `GpuDepth`); a dropped tracklet message goes on empty. A depth without a confidence is a fault: it is
    dropped and counted in the same way, and logged once. Frames and tracklet messages are taken in the order they came.

    The camera's tracklets come here too (`submit_tracklets`): those marked straight pass, the others this
    thread straightens and mirrors as the frame they were found in, whose reprojection and mirror
    `submit_frame` notes by capture time (`TrackletStraightening`, a dropped frame included), and hands on; before their
    camera's first frame they go on empty, counted in `dropped`.

    Input:  BGR uint8 (H, W, 3), grayscale uint8 (H, W) or packed NV12 uint8 (H * 3 / 2, W)
    Output: float16 RGB CHW [0, 1] tensors keyed by cam_id
    """

    def __init__(self, settings: SerialUploaderSettings) -> None:
        self.settings: SerialUploaderSettings = settings
        self._image_upload: ImageUpload = ImageUpload()
        self._stream: torch.cuda.Stream = torch.cuda.Stream()
        self._aligners: dict[int, DepthAligner] = {}
        # Each camera's depth alignment, the depth's size, and what they make: to_ray, to_uv, the aligned size
        self._projections: dict[int, tuple[DepthAlignment | None, tuple[int, int], np.ndarray, np.ndarray, tuple[int, int]]] = {}
        self._timer: PerformanceTimer = PerformanceTimer(
            name="GPU Image Upload  ", sample_count=200, report_interval=100,
            color="green", omit_init=25,
        )
        self._gpu_image_callbacks: Broadcast[[GpuImage]] = Broadcast(name="SerialUploader image")
        self._snapshot_callbacks: Broadcast[[ImageSnapshot]] = Broadcast(name="SerialUploader snapshot")
        self._finished_image_callbacks: Broadcast[[GpuImage]] = Broadcast(name="SerialUploader finished image")
        self._gpu_depth_callbacks: Broadcast[[GpuDepth]] = Broadcast(name="SerialUploader depth")
        self._finished_depth_callbacks: Broadcast[[GpuDepth]] = Broadcast(name="SerialUploader finished depth")
        self._finish_timer: PerformanceTimer = PerformanceTimer(name="Wait upload finished")
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name="SerialUploader tracklet")
        self._faulty: int = 0       # depth frames that came without a confidence
        self._early: int = 0        # tracklet messages that came before their camera's first frame, not straight
        # How long a frame and a tracklet message wait in their queue for this thread (ms), as timer samples
        self._frame_wait: PerformanceTimer = PerformanceTimer(name="Wait upload")
        self._tracklet_wait: PerformanceTimer = PerformanceTimer(name="Wait upload tracklets")
        self._straightening: TrackletStraightening = TrackletStraightening()
        # Frames by camera and kind and tracklet messages, `QUEUED` each
        self._stage: Stage[_Item] = Stage('SerialUploader', job=self._run, drop=self._dropped, key=_key,
                                          size=QUEUED, on_dropped=self._count_dropped)
        self._fault_warning: DropWarning = DropWarning('SerialUploader', 'depth without a confidence')
        self._early_warning: DropWarning = DropWarning('SerialUploader', 'tracklets before a frame')

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def submit_frame(self, frame: CameraFrame) -> None:
        """A camera frame callback, on the camera's thread: queues the frame and returns."""
        if frame.kind == FrameType.VIDEO:
            self._straightening.note(frame)
        self._stage.submit((frame, time.perf_counter()))

    def submit_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet callback, on its thread: queues the message and returns."""
        self._stage.submit((cam_tracklets, time.perf_counter()))

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        """The camera's tracklets, straightened and mirrored as the images are, on this thread."""
        self._tracklet_callbacks.add_callback(callback)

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
        now: float = time.perf_counter()
        self._fault_warning.warn(now)
        self._frame_wait.add_time((now - queued) * 1000.0, report=False)
        if value.kind == FrameType.VIDEO:
            self._upload(value)
        elif value.kind == FrameType.DEPTH:
            if value.confidence is None:
                self._faulty += 1
                self._count_dropped(self._stage.dropped)
                self._fault_warning.add()
                if self._faulty == 1:
                    logger.error("SerialUploader: camera %d's depth came without a confidence; such a depth is dropped", value.cam_id)
                self._dropped(item)
            else:
                self._upload_depth(value)

    def _count_dropped(self, total: int) -> None:
        self.settings.dropped = total + self._faulty + self._early

    def _dropped(self, item: _Item) -> None:
        """A dropped item, in its place: a color frame as a snapshot whose image is None, a depth as a `GpuDepth` whose
        depth is None, to the depth callbacks and the finished ones; a tracklet message as an empty one, as no players
        seen."""
        frame = item[0]
        if not isinstance(frame, CameraFrame):
            self._tracklet_callbacks(emptied(frame))
            return
        if frame.kind == FrameType.VIDEO:
            self._snapshot_callbacks(({frame.cam_id: None}, {frame.cam_id: frame.timestamp}, None))
        elif frame.kind == FrameType.DEPTH:
            dropped: GpuDepth = GpuDepth(frame.cam_id, frame.timestamp, None, None)
            self._gpu_depth_callbacks(dropped)
            self._finished_depth_callbacks(dropped)

    def add_gpu_image_callback(self, callback: GpuImageCallback) -> None:
        """Every uploaded image, with its capture time and the event that says it is written, on this thread."""
        self._gpu_image_callbacks.add_callback(callback)

    def add_snapshot_callback(self, callback: ImageSnapshotCallback) -> None:
        """Every uploaded color image as an `ImageSnapshot` of one: the image, its capture
        time and the event that says it is written, on this thread, after the image callbacks."""
        self._snapshot_callbacks.add_callback(callback)


    def add_finished_gpu_image_callback(self, callback: GpuImageCallback) -> None:
        """Every uploaded image, written, on this thread, last."""
        self._finished_image_callbacks.add_callback(callback)

    def add_finished_gpu_depth_callback(self, callback: GpuDepthCallback) -> None:
        """Every uploaded depth frame, written, on this thread, after the depth callbacks."""
        self._finished_depth_callbacks.add_callback(callback)

    def _finish(self) -> bool:
        """This thread waits for its stream: whether what it queued is written."""
        start: float = time.perf_counter()
        try:
            self._stream.synchronize()
        except Exception:
            logger.exception("SerialUploader: the wait for its stream failed")
            return False
        self._finish_timer.add_time((time.perf_counter() - start) * 1000.0, report=False)
        return True

    def add_gpu_depth_callback(self, callback: GpuDepthCallback) -> None:
        """Every uploaded depth frame, in its place among the images, with the event that says it is written, on this thread."""
        self._gpu_depth_callbacks.add_callback(callback)

    def _upload(self, frame: CameraFrame) -> None:
        """A color frame to the GPU (`ImageUpload`, one frame), handed on as a `GpuImage` and as an `ImageSnapshot`
        of one."""
        cam_id: int = frame.cam_id
        start = time.perf_counter()
        images, ready = self._image_upload.upload([frame], self._stream)
        rgb: torch.Tensor = images[0]
        self._timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

        gpu_image: GpuImage = GpuImage(cam_id, frame.timestamp, rgb, ready, frame)
        snapshot: ImageSnapshot = ({cam_id: rgb}, {cam_id: frame.timestamp}, ready)
        self._gpu_image_callbacks(gpu_image)
        self._snapshot_callbacks(snapshot)
        if self._finished_image_callbacks and self._finish():
            self._finished_image_callbacks(gpu_image)

    def _upload_depth(self, frame: CameraFrame) -> None:
        """A depth frame to the GPU: meters and its confidence, moved onto the color's straight view at its own grid,
        its sides swapped with the color's for a quarter turn, and handed on."""
        assert frame.confidence is not None        # one without was dropped (`_run`)
        cam_id: int = frame.cam_id
        image: np.ndarray = frame.image
        size: tuple[int, int] = (image.shape[1], image.shape[0])
        projection = self._projections.get(cam_id)
        if projection is None or projection[0] is not frame.alignment or projection[1] != size:
            projection = (frame.alignment, size, *depth_projection(frame.alignment, size), aligned_depth_size(size, frame.alignment))
            self._projections[cam_id] = projection
        _, _, to_ray, to_uv, aligned_size = projection
        if frame.reprojection is not None:
            aligned_size = straight_depth_size(aligned_size, frame.reprojection)
        aligner: DepthAligner = self._aligners.setdefault(cam_id, DepthAligner())

        key: tuple[int, str] = (cam_id, 'depth')       # beside the color stacks' keys in the upload's ring
        staging: torch.Tensor = self._image_upload.staging.buffer(key, image.shape, torch.from_numpy(image[:0]).dtype)
        staging.copy_(torch.from_numpy(image))
        confidence_key: tuple[int, str] = (cam_id, 'confidence')
        confidence: torch.Tensor = self._image_upload.staging.buffer(confidence_key, frame.confidence.shape, torch.uint8)
        confidence.copy_(torch.from_numpy(frame.confidence))
        with torch.cuda.stream(self._stream):
            depth: torch.Tensor = aligner.align_staged(staging, confidence, to_ray, to_uv, frame.reprojection, frame.mirror,
                                                       aligned_size, kernels=self.settings.depth_kernels)
            ready: torch.cuda.Event = torch.cuda.Event()
            ready.record(self._stream)
        self._image_upload.staging.queued(key, ready)
        self._image_upload.staging.queued(confidence_key, ready)

        gpu_depth: GpuDepth = GpuDepth(cam_id, frame.timestamp, depth, ready)
        self._gpu_depth_callbacks(gpu_depth)
        if self._finished_depth_callbacks:
            self._finished_depth_callbacks(gpu_depth if self._finish() else GpuDepth(cam_id, frame.timestamp, None, None))
