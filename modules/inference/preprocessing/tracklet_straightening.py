"""The straightening of what a camera finds in its frames: each camera's frames' reprojection and mirror noted by capture
time, and the camera's tracklets, pose crops and poses, straightened and mirrored as the frame they were found in, as the
uploader makes its image."""

from collections import deque
from dataclasses import replace
from threading import Lock

from modules.camera import CameraCrops, CameraFrame, CameraPoses, CameraTracklet, CameraTracklets, Reprojection, \
    corrected_keypoints, corrected_roi, mirror_keypoints, mirror_roi
from modules.utils import Rect

NOTED: int = 16             # color frames per camera whose straightening is kept for their tracklets, which come about 2 frames later

# A color frame's way into the image the uploader makes: its reprojection and its mirror
Straightening = tuple[Reprojection | None, bool]
AS_DELIVERED: Straightening = (None, False)


class TrackletStraightening:
    """Each camera's last `NOTED` color frames' straightening, by capture time (`note`, on the submitting thread), and
    a message straightened by its frame's (on its reader's thread). A message whose frame is
    no longer noted takes the newest frame's; tracklets `straightened` already, or of a camera without frames yet, pass
    as they are."""

    def __init__(self) -> None:
        self._noted: dict[int, deque[tuple[float, Straightening]]] = {}    # per camera: (capture, its straightening)
        self._lock: Lock = Lock()

    def note(self, frame: CameraFrame) -> None:
        """A color frame's straightening, kept for what is found in it."""
        with self._lock:
            noted = self._noted.setdefault(frame.cam_id, deque(maxlen=NOTED))
            noted.append((frame.timestamp, (frame.reprojection, frame.mirror)))

    def straightened(self, cam_tracklets: CameraTracklets) -> CameraTracklets:
        """The tracklets in the image the uploader makes, as their frame is straightened and mirrored."""
        if cam_tracklets.straightened:
            return cam_tracklets
        return straightened_tracklets(cam_tracklets, *self._straightening_at(cam_tracklets))

    def straightened_crops(self, cam_crops: CameraCrops) -> CameraCrops:
        """The camera's pose crops in the image the uploader makes, as their frame is straightened and mirrored."""
        straightening: Straightening = self._straightening_at(cam_crops)
        return replace(cam_crops, crops=[crop if crop.box is None else replace(crop, box=_straight_roi(crop.box, straightening))
                                         for crop in cam_crops.crops])

    def straightened_poses(self, cam_poses: CameraPoses) -> CameraPoses:
        """The camera's poses in the image the uploader makes, as their frame is straightened and mirrored: their points
        moved by the map, then mirrored."""
        reprojection, mirror = self._straightening_at(cam_poses)
        poses = []
        for pose in cam_poses.poses:
            keypoints = pose.keypoints if reprojection is None else corrected_keypoints(pose.keypoints, reprojection)
            if mirror:
                keypoints = mirror_keypoints(keypoints)
            assert keypoints is not None
            poses.append(replace(pose, keypoints=keypoints))
        return replace(cam_poses, poses=poses)

    def _straightening_at(self, message: CameraTracklets | CameraCrops | CameraPoses) -> Straightening:
        """The straightening of the message's frame, the newest frame's when it is no longer noted; none for a camera
        without frames yet."""
        with self._lock:
            noted = self._noted.get(message.cam_id)
            if not noted:
                return AS_DELIVERED
            for timestamp, straightening in reversed(noted):
                if timestamp == message.timestamp:
                    return straightening
            return noted[-1][1]


def straightened_tracklets(cam_tracklets: CameraTracklets, reprojection: Reprojection | None,
                           mirror: bool) -> CameraTracklets:
    """The tracklets in the frame as the uploader makes it, as the image is: their boxes straightened by their frame's
    reprojection, then mirrored as the frame is, in `CameraFrame`'s order."""
    tracklets: list[CameraTracklet] = [replace(tracklet, roi=_straight_roi(tracklet.roi, (reprojection, mirror)))
                                       for tracklet in cam_tracklets.tracklets]
    return replace(cam_tracklets, tracklets=tracklets, straightened=True)


def _straight_roi(roi: Rect, straightening: Straightening) -> Rect:
    reprojection, mirror = straightening
    if reprojection is not None:
        roi = corrected_roi(roi, reprojection)
    return mirror_roi(roi) if mirror else roi
