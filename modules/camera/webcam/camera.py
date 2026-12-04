"""The webcam backend: the PC's own camera through OpenCV (`cv2.VideoCapture`) on the camera
contract, for development without the installation's camera, at the highest rate its driver gives. `start()` opens
the device; one that cannot be opened is a warning and the camera stays unconnected: a webcam is not searched for
again."""

import logging
import time
from threading import Thread

import cv2
import numpy as np

from .. import CameraFrame, CameraParts, CameraStatus, StreamMeter, FrameType, CameraFrameCallback, CameraTrackletCallback, \
    rotation_reprojection
from modules.utils import Broadcast, Waker

from .settings import WebcamCameraSettings

logger = logging.getLogger(__name__)

READ_RETRY: float = 0.01        # s after a failed read before the next
ASKED_FPS: float = 1000.0       # the rate asked of the driver, above any webcam's: it gives its highest


class Camera(Thread):
    """A `CameraSource` on a webcam. Every frame carries its rotation as its reprojection and the settings' mirror.
    No detector: no tracklets. Its one part is its video, which has no requested rate."""

    def __init__(self, settings: WebcamCameraSettings, cam_id: int = 0, index: int = 0) -> None:
        super().__init__(name='WebCamera', daemon=True)
        self.settings: WebcamCameraSettings = settings
        self.cam_id: int = cam_id
        self.rotation: int = int(settings.rotation)     # ° the camera is turned about its lens axis, fixed at start
        self.index: int = index                 # the device's index for OpenCV

        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='webcam frame')
        self.video: StreamMeter = StreamMeter(settings.sensor, 'video')
        self.parts: CameraParts = CameraParts(settings, self.video)

        self.running: bool = False
        self._waker: Waker = Waker()            # set by stop: ends the wait after a failed read at once
        self._capture: cv2.VideoCapture | None = None

    @property
    def connected(self) -> bool:
        return self._capture is not None

    def update(self, now: float) -> None:
        """The video's readings at `now` (perf_counter), and the camera's verdict, on the app's tick."""
        self.video.update(now)
        self.parts.update(self.running)

    def status(self) -> CameraStatus:
        return self.parts.status

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        pass    # no detector on this camera: nothing to deliver

    # LIFECYCLE
    def start(self) -> None:
        if self.running:
            return
        capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            logger.warning('Webcam %d cannot be opened', self.index)
            capture.release()
            return
        capture.set(cv2.CAP_PROP_FPS, ASKED_FPS)
        self._capture = capture
        self.running = self.settings.running = True
        super().start()

    def stop(self) -> None:
        self.running = False
        self._waker.set()

    def join(self, timeout: float | None = None) -> None:
        if self.ident is not None:      # started
            super().join(timeout)
        if not self.is_alive():
            self._waker.close()

    def run(self) -> None:
        capture: cv2.VideoCapture | None = self._capture
        assert capture is not None
        try:
            while self.running:
                try:
                    ok, image = capture.read()
                    if ok:
                        self._emit(image)
                        continue
                except Exception:
                    logger.exception('Webcam %d: a frame failed', self.index)
                self._waker.wait(time.perf_counter() + READ_RETRY)
        finally:
            # the thread first: it was reading from the device
            self.settings.running = False
            self._capture = None
            capture.release()

    def _emit(self, image: np.ndarray) -> None:
        """The frame becomes the contract's: as delivered, its rotation and its mirror to do, with its host time on
        the one clock."""
        arrival: float = time.perf_counter()
        self.video.add(arrival)
        self._frame_callbacks(CameraFrame(cam_id=self.cam_id, kind=FrameType.VIDEO, image=image,
                                         timestamp=arrival,
                                         reprojection=rotation_reprojection((image.shape[1], image.shape[0]), self.rotation),
                                         mirror=self.settings.mirror, straightened=False))
