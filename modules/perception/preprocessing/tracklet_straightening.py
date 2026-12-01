"""The straightening of what a camera finds in its frames: each camera's frames' reprojection and mirror noted by capture
time, and the camera's tracklets, pose crops and poses, straightened and mirrored as the frame they were found in, as the
uploader makes its image."""

from collections import deque
from dataclasses import replace
from threading import Lock
from typing import TypeVar

from modules.camera import CameraCrops, CameraFrame, CameraPose, CameraPoses, CameraTracklet, CameraTracklets, Reprojection, \
    corrected_keypoints, corrected_roi, mirror_keypoints, mirror_roi
from modules.utils import Rect

NOTED: int = 16             # color frames per camera whose straightening is kept for their tracklets, which come about 2 frames later

# A color frame's way into the image the uploader makes: its reprojection and its mirror
Straightening = tuple[Reprojection | None, bool]
Message = TypeVar('Message', CameraTracklets, CameraCrops, CameraPoses)


class TrackletStraightening:
    """Each camera's last `NOTED` color frames' straightening, by capture time (`note`, on the submitting thread), and
    a message straightened by its frame's (on its reader's thread) and marked `straightened`. A message marked already
    passes as it is; one whose frame is no longer noted takes the newest frame's; one of a camera without frames yet
    cannot be straightened."""

    def __init__(self) -> None:
        self._noted: dict[int, deque[tuple[float, Straightening]]] = {}    # per camera: (capture, its straightening)
        self._lock: Lock = Lock()

    def note(self, frame: CameraFrame) -> None:
        """A color frame's straightening, kept for what is found in it."""
        with self._lock:
            noted = self._noted.setdefault(frame.cam_id, deque(maxlen=NOTED))
            noted.append((frame.timestamp, (frame.reprojection, frame.mirror)))

    def straightened(self, message: Message) -> Message | None:
        """The message in the image the uploader makes, as its frame is straightened and mirrored; None of a camera
        without frames yet, to go on `emptied`."""
        if message.straightened:
            return message
        straightening: Straightening | None = self._straightening_at(message.cam_id, message.timestamp)
        return None if straightening is None else straightened_message(message, straightening)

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


def emptied(message: Message) -> Message:
    """The message with nothing found in it, marked `straightened`, as one dropped goes on."""
    if isinstance(message, CameraTracklets):
        return replace(message, tracklets=[], straightened=True)
    if isinstance(message, CameraCrops):
        return replace(message, crops=[], straightened=True)
    return replace(message, poses=[], straightened=True)


def straightened_message(message: Message, straightening: Straightening) -> Message:
    """The message in the image as the uploader makes it: its boxes and points straightened by their frame's
    reprojection, then mirrored as the frame is, in `CameraFrame`'s order."""
    if isinstance(message, CameraTracklets):
        tracklets: list[CameraTracklet] = [replace(tracklet, roi=_straight_roi(tracklet.roi, straightening)) for tracklet in message.tracklets]
        return replace(message, tracklets=tracklets, straightened=True)
    if isinstance(message, CameraCrops):
        crops = [replace(crop, box=_straight_roi(crop.box, straightening)) for crop in message.crops]
        return replace(message, crops=crops, straightened=True)
    return replace(message, poses=[_straight_pose(pose, straightening) for pose in message.poses], straightened=True)


def _straight_roi(roi: Rect, straightening: Straightening) -> Rect:
    reprojection, mirror = straightening
    if reprojection is not None:
        roi = corrected_roi(roi, reprojection)
    return mirror_roi(roi) if mirror else roi


def _straight_pose(pose: CameraPose, straightening: Straightening) -> CameraPose:
    reprojection, mirror = straightening
    keypoints = pose.keypoints if reprojection is None else corrected_keypoints(pose.keypoints, reprojection)
    if mirror:
        keypoints = mirror_keypoints(keypoints)
    assert keypoints is not None        # None only for None
    return replace(pose, keypoints=keypoints, box=_straight_roi(pose.box, straightening))
