"""The serial uploader: the camera's one hand-off, each frame onto the GPU on its own, the moment it
comes. The camera's thread queues its frames here and returns; this thread puts each on the GPU and hands it on, in
arrival order."""

import time
import logging
from collections import deque
from threading import Lock

import numpy as np
import torch

from modules.camera import CAPTURE_TOLERANCE, CameraFrame, CameraTracklets, DepthAlignment, FrameType, TrackletCallback, \
    Reprojection, aligned_depth_size, depth_projection, straightened_tracklets
from modules.settings import BaseSettings, Field
from modules.utils import Broadcast, PerformanceTimer, Stage
from .depth_align import DepthAligner
from .image_upload import ImageUpload
from .source import GpuDepth, GpuDepthCallback, GpuImage, GpuImageCallback, ImageSnapshot, ImageSnapshotCallback

logger = logging.getLogger(__name__)

QUEUED: int = 2             # frames of a kind waiting per camera; beyond that the oldest is dropped and counted
NOTED: int = 16             # color frames per camera whose straightening is kept for their tracklets, which come about 2 frames later

# A color frame's way into the image the uploader makes: its reprojection, turn (`rotate90`), `flip_v` and `flip_h`
Straightening = tuple[Reprojection | None, bool, bool, bool]
AS_DELIVERED: Straightening = (None, False, False, False)

_Item = tuple[CameraFrame | CameraTracklets, float]     # a frame or a tracklet message, with the moment it was queued


def _key(item: _Item) -> tuple[int, FrameType] | str:
    """A frame's camera and kind, each with its own room; the tracklet messages one key, never full."""
    value = item[0]
    return (value.cam_id, value.kind) if isinstance(value, CameraFrame) else 'tracklets'


class SerialUploaderSettings(BaseSettings):
    """How the serial uploader does its GPU work."""
    depth_kernels: Field[bool] = Field(True, description="Align the depth with CUDA kernels compiled at runtime; off, with torch ops as a CUDA graph")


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
    a depth as a `GpuDepth`). Frames and tracklet messages are taken in the order they came.

    The camera's tracklets come here too (`submit_tracklets`), as its model found them in the frame as delivered: this
    thread straightens, turns and flips them as the frame they were found in, whose reprojection, turn and flips
    `submit_frame` notes by capture time (`NOTED` frames, a dropped one included), and hands them on; none is dropped.
    Tracklets whose frame is no longer noted take the newest frame's; tracklets `straightened` already pass as they are.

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
        # How long a frame and a tracklet message wait in their queue for this thread (ms), as timer samples
        self._frame_wait: PerformanceTimer = PerformanceTimer(name="Wait upload")
        self._tracklet_wait: PerformanceTimer = PerformanceTimer(name="Wait upload tracklets")
        self._straightening: dict[int, deque[tuple[float, Straightening]]] = {}  # per camera: (capture, its straightening)
        self._lock: Lock = Lock()                   # the straightenings, noted on the camera's thread
        self._refused_depth: bool = False           # a depth frame still to be turned or flipped top to bottom was refused
        # Frames by camera and kind, `QUEUED` each; tracklet messages never dropped: a tracker needs every one
        self._stage: Stage[_Item] = Stage('SerialUploader', job=self._run, drop=self._dropped, key=_key,
                                          size=QUEUED)

    @property
    def dropped(self) -> int:
        """Frames dropped because this thread had not taken the ones before them yet."""
        return self._stage.dropped

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def submit_frame(self, frame: CameraFrame) -> None:
        """A camera frame callback, on the camera's thread: queues the frame and returns."""
        if frame.kind == FrameType.VIDEO:
            with self._lock:
                noted = self._straightening.setdefault(frame.cam_id, deque(maxlen=NOTED))
                noted.append((frame.timestamp, (frame.reprojection, frame.rotate90, frame.flip_v, frame.flip_h)))
        self._stage.submit((frame, time.perf_counter()))

    def submit_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklet callback, on its thread: queues the message and returns."""
        self._stage.submit((cam_tracklets, time.perf_counter()))

    def add_tracklet_callback(self, callback: TrackletCallback) -> None:
        """The camera's tracklets, straightened and mirrored as the images are, on this thread."""
        self._tracklet_callbacks.add_callback(callback)

    def _run(self, item: _Item) -> None:
        value, queued = item
        if isinstance(value, CameraTracklets):
            self._tracklet_wait.add_time((time.perf_counter() - queued) * 1000.0, report=False)
            with self._lock:
                straightening: Straightening = self._straightening_at(value)
            self._hand_on_tracklets(value, straightening)
            return
        self._frame_wait.add_time((time.perf_counter() - queued) * 1000.0, report=False)
        if value.kind == FrameType.VIDEO:
            self._upload(value)
        elif value.kind == FrameType.DEPTH:
            self._upload_depth(value)

    def _dropped(self, item: _Item) -> None:
        """A dropped frame (tracklets are never dropped), in its place: a color one as a snapshot whose image is None, a
        depth as a `GpuDepth` whose depth is None, to the depth callbacks and the finished ones."""
        frame = item[0]
        if not isinstance(frame, CameraFrame):
            return
        if frame.kind == FrameType.VIDEO:
            self._snapshot_callbacks(({frame.cam_id: None}, {frame.cam_id: frame.timestamp}, None))
        elif frame.kind == FrameType.DEPTH:
            dropped: GpuDepth = GpuDepth(frame.cam_id, frame.timestamp, None, None)
            self._gpu_depth_callbacks(dropped)
            self._finished_depth_callbacks(dropped)

    def _straightening_at(self, cam_tracklets: CameraTracklets) -> Straightening:
        """The straightening of the frame the tracklets were found in, the newest frame's when it is no longer noted;
        none for tracklets straightened already or a camera without frames yet. Under the lock."""
        noted = self._straightening.get(cam_tracklets.cam_id)
        if cam_tracklets.straightened or not noted:
            return AS_DELIVERED
        for timestamp, straightening in reversed(noted):
            if abs(timestamp - cam_tracklets.timestamp) <= CAPTURE_TOLERANCE:
                return straightening
        return noted[-1][1]

    def _hand_on_tracklets(self, cam_tracklets: CameraTracklets, straightening: Straightening) -> None:
        if not cam_tracklets.straightened:
            cam_tracklets = straightened_tracklets(cam_tracklets, *straightening)
        self._tracklet_callbacks(cam_tracklets)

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

    def _finish(self) -> None:
        """This thread waits for its stream: what it queued is written."""
        start: float = time.perf_counter()
        self._stream.synchronize()
        self._finish_timer.add_time((time.perf_counter() - start) * 1000.0, report=False)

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
        if self._finished_image_callbacks:
            self._finish()
            self._finished_image_callbacks(gpu_image)

    def _upload_depth(self, frame: CameraFrame) -> None:
        """A depth frame to the GPU: meters and its confidence, moved onto the color's view at its own grid, and handed on.
        The alignment straightens and mirrors only: a depth frame still to be turned or flipped top to bottom is
        refused, with an error once."""
        if frame.rotate90 or frame.flip_v:
            if not self._refused_depth:
                self._refused_depth = True
                logger.error("SerialUploader: camera %d's depth frames carry rotate90 or flip_v, which the depth's "
                             "alignment does not apply; they are not uploaded", frame.cam_id)
            return
        cam_id: int = frame.cam_id
        image: np.ndarray = frame.image
        size: tuple[int, int] = (image.shape[1], image.shape[0])
        projection = self._projections.get(cam_id)
        if projection is None or projection[0] is not frame.alignment or projection[1] != size:
            projection = (frame.alignment, size, *depth_projection(frame.alignment, size), aligned_depth_size(size, frame.alignment))
            self._projections[cam_id] = projection
        _, _, to_ray, to_uv, aligned_size = projection
        aligner: DepthAligner = self._aligners.setdefault(cam_id, DepthAligner())

        key: tuple[int, str] = (cam_id, 'depth')       # beside the color stacks' keys in the upload's ring
        staging: torch.Tensor = self._image_upload.staging.buffer(key, image.shape, torch.from_numpy(image[:0]).dtype)
        staging.copy_(torch.from_numpy(image))
        confidence_key: tuple[int, str] = (cam_id, 'confidence')
        confidence: torch.Tensor | None = None
        if frame.confidence is not None:
            confidence = self._image_upload.staging.buffer(confidence_key, frame.confidence.shape, torch.uint8)
            confidence.copy_(torch.from_numpy(frame.confidence))
        with torch.cuda.stream(self._stream):
            depth: torch.Tensor = aligner.align_staged(staging, confidence, to_ray, to_uv, frame.reprojection, frame.flip_h,
                                                       aligned_size, kernels=self.settings.depth_kernels)
            ready: torch.cuda.Event = torch.cuda.Event()
            ready.record(self._stream)
        self._image_upload.staging.queued(key, ready)
        if confidence is not None:
            self._image_upload.staging.queued(confidence_key, ready)

        gpu_depth: GpuDepth = GpuDepth(cam_id, frame.timestamp, depth, ready)
        self._gpu_depth_callbacks(gpu_depth)
        if self._finished_depth_callbacks:
            self._finish()
            self._finished_depth_callbacks(gpu_depth)
