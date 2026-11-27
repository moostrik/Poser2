"""The device tracker's tracklets as the contract's: their statuses, of which the `ObjectTracker` has exactly these
four, and one tracklet in the frame as delivered."""

import depthai as dai
from numpy import ndarray

from .. import CameraTracklet, TrackingStatus
from modules.utils import Rect

TRACKING_STATUS: dict[dai.Tracklet.TrackingStatus, TrackingStatus] = {
    dai.Tracklet.TrackingStatus.NEW: TrackingStatus.NEW,
    dai.Tracklet.TrackingStatus.TRACKED: TrackingStatus.TRACKED,
    dai.Tracklet.TrackingStatus.LOST: TrackingStatus.LOST,
    dai.Tracklet.TrackingStatus.REMOVED: TrackingStatus.REMOVED,
}


def camera_tracklet(tracklet: dai.Tracklet, cam_id: int, timestamp: float,
                    keypoints: ndarray | None = None) -> CameraTracklet:
    """One device tracklet as the contract's, in the frame as delivered, with the keypoints a pose model found for it;
    the uploader straightens and mirrors it with its frame."""
    roi = Rect(tracklet.roi.x, tracklet.roi.y, tracklet.roi.width, tracklet.roi.height)
    return CameraTracklet(cam_id=cam_id, id=tracklet.id, status=TRACKING_STATUS[tracklet.status], roi=roi,
                          age=tracklet.age, timestamp=timestamp, keypoints=keypoints)
