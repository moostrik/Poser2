"""The tracklets' straightening in the upload: each camera's frames' reprojection and mirror noted by capture time, and
the camera's tracklets, and its pose crops, straightened and mirrored as the frame they were found in, as the uploader
makes its image."""

from collections import deque
from dataclasses import replace
from threading import Lock

from modules.camera import CameraCrop, CameraCrops, CameraFrame, CameraTracklet, CameraTracklets, Reprojection, \
    corrected_keypoints, corrected_roi, mirror_keypoints, mirror_roi
from modules.utils import Rect

NOTED: int = 16             # color frames per camera whose straightening is kept for their tracklets, which come about 2 frames later

# A color frame's way into the image the uploader makes: its reprojection and its mirror
Straightening = tuple[Reprojection | None, bool]
AS_DELIVERED: Straightening = (None, False)


class TrackletStraightening:
    """Each camera's last `NOTED` color frames' straightening, by capture time (`note`, on the submitting thread), and
    a tracklet message straightened by its frame's (`straightened`, on the uploader's thread). Tracklets whose frame is
    no longer noted take the newest frame's; tracklets `straightened` already, or of a camera without frames yet, pass
    as they are."""

    def __init__(self) -> None:
        self._noted: dict[int, deque[tuple[float, Straightening]]] = {}    # per camera: (capture, its straightening)
        self._lock: Lock = Lock()

    def note(self, frame: CameraFrame) -> None:
        """A color frame's straightening, kept for its tracklets."""
        with self._lock:
            noted = self._noted.setdefault(frame.cam_id, deque(maxlen=NOTED))
            noted.append((frame.timestamp, (frame.reprojection, frame.mirror)))

    def straightened(self, cam_tracklets: CameraTracklets) -> CameraTracklets:
        """The tracklets in the image the uploader makes, as their frame is straightened and mirrored."""
        if cam_tracklets.straightened:
            return cam_tracklets
        return straightened_tracklets(cam_tracklets, *self._straightening_at(cam_tracklets))

    def straightened_crops(self, cam_crops: CameraCrops) -> list[CameraCrop]:
        """The camera's pose crops in the image the uploader makes, as their frame is straightened and mirrored."""
        reprojection, mirror = self._straightening_at(cam_crops)
        crops: list[CameraCrop] = []
        for each in cam_crops.crops or []:
            box: Rect = each.box if reprojection is None else corrected_roi(each.box, reprojection)
            crops.append(CameraCrop(each.track_id, mirror_roi(box) if mirror else box))
        return crops

    def _straightening_at(self, message: CameraTracklets | CameraCrops) -> Straightening:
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
    """The tracklets in the frame as the uploader makes it, as the image is: straightened by their frame's
    reprojection, its points moved by the map, then mirrored as the frame is, in `CameraFrame`'s order."""
    tracklets: list[CameraTracklet] = []
    for tracklet in cam_tracklets.tracklets:
        roi, keypoints = tracklet.roi, tracklet.keypoints
        if reprojection is not None:
            roi, keypoints = corrected_roi(roi, reprojection), corrected_keypoints(keypoints, reprojection)
        if mirror:
            roi, keypoints = mirror_roi(roi), mirror_keypoints(keypoints)
        tracklets.append(replace(tracklet, roi=roi, keypoints=keypoints))
    return replace(cam_tracklets, tracklets=tracklets, straightened=True)
