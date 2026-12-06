"""The straightening of what a camera finds in its frames: each camera's frames' reprojection and mirror noted by capture
time, and the camera's tracklets, straightened and mirrored as the frame they were found in, as the uploader makes its
image. Both uploaders hold one and keep only their callbacks."""

import time

from collections import deque
from dataclasses import replace
from threading import Lock

from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, Reprojection, corrected_roi, mirror_roi
from modules.utils import DropWarning, PerformanceTimer, Rect

NOTED: int = 16             # color frames per camera whose straightening is kept for their tracklets, which come about 2 frames later

# A color frame's way into the image the uploader makes: its reprojection and its mirror
Straightening = tuple[Reprojection | None, bool]


class TrackletStraightening:
    """Each camera's last `NOTED` color frames' straightening, by capture time (`note`, on the submitting thread), and
    a message straightened by its frame's (on its reader's thread) and marked `straightened`. A message marked already
    passes as it is; one whose frame is no longer noted takes the newest frame's; one of a camera without frames yet
    cannot be straightened and goes on emptied, counted under `stage`, the uploader's name. How long a message waited
    for its reader is a timer sample."""

    def __init__(self, stage: str) -> None:
        self._noted: dict[int, deque[tuple[float, Straightening]]] = {}    # per camera: (capture, its straightening)
        self._lock: Lock = Lock()
        self._early_warning: DropWarning = DropWarning(stage, 'tracklets before a frame')
        self._wait: PerformanceTimer = PerformanceTimer(name="Wait upload tracklets")

    def note(self, frame: CameraFrame) -> None:
        """A color frame's straightening, kept for what is found in it."""
        with self._lock:
            noted = self._noted.setdefault(frame.cam_id, deque(maxlen=NOTED))
            noted.append((frame.timestamp, (frame.reprojection, frame.mirror)))

    def straightened(self, message: CameraTracklets, queued: float) -> CameraTracklets:
        """The message in the image the uploader makes, as its frame is straightened and mirrored; `emptied` of a camera
        without frames yet, counted. `queued`: when it was queued for its reader (`perf_counter`)."""
        now: float = time.perf_counter()
        self._wait.add_time((now - queued) * 1000.0, report=False)
        if message.straightened:
            return message
        straightening: Straightening | None = self._straightening_at(message.cam_id, message.timestamp)
        if straightening is None:
            self._early_warning.add()
            self._early_warning.warn(now)
            return emptied(message)
        return straightened_message(message, straightening)

    def _straightening_at(self, cam_id: int, capture: float) -> Straightening | None:
        """The straightening of the frame captured at `capture`, the newest frame's when it is no longer noted; None for
        a camera without frames yet."""
        with self._lock:
            noted = self._noted.get(cam_id)
            if not noted:
                return None
            for timestamp, straightening in reversed(noted):
                if timestamp == capture:
                    return straightening
            return noted[-1][1]


def emptied(message: CameraTracklets) -> CameraTracklets:
    """The message with nothing found in it, marked `straightened`, as one dropped goes on."""
    return replace(message, tracklets=[], straightened=True)


def straightened_message(message: CameraTracklets, straightening: Straightening) -> CameraTracklets:
    """The message in the image as the uploader makes it: its boxes straightened by their frame's reprojection, then
    mirrored as the frame is, in `CameraFrame`'s order."""
    tracklets: list[CameraTracklet] = [replace(tracklet, roi=_straight_roi(tracklet.roi, straightening)) for tracklet in message.tracklets]
    return replace(message, tracklets=tracklets, straightened=True)


def _straight_roi(roi: Rect, straightening: Straightening) -> Rect:
    reprojection, mirror = straightening
    if reprojection is not None:
        roi = corrected_roi(roi, reprojection)
    return mirror_roi(roi) if mirror else roi
