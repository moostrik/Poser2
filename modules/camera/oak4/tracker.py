"""The OAK4's object tracker: its stage on the device, on the detections the detector keeps, and its receiver on the
host, which hands each frame's tracklets on as the contract's."""

import time
from collections.abc import Callable

import depthai as dai

from modules.utils import DropWarning

from .. import CameraTracklet, TrackletDict
from ..oak_device import SequenceGaps, TRACKER_PERSON_LABEL, camera_tracklet, capture_time

from .models import TRACKER_TYPE
from .pose_crop import LOST_TIME

# The hand-over to the camera's callbacks: a frame's tracklets, its capture time, their arrival, and the players held
# with them; None from a pipeline that picks nobody
TrackletEmit = Callable[[list[CameraTracklet], float, float, 'TrackletDict[None] | None'], None]


def add_tracker(pipeline: dai.Pipeline, frames: dai.Node.Output, detections: dai.Node.Output, fps: float) -> dai.Node.Output:
    """The device's object tracker on the players; `frames` are the frames the detections were made
    on (the network's passthrough), so it only ever sees frames that were inferred, at the camera's `fps`. A lost track
    ends after `LOST_TIME`, counted in its messages."""
    tracker: dai.node.ObjectTracker = pipeline.create(dai.node.ObjectTracker)
    tracker.setTrackletMaxLifespan(round(LOST_TIME * fps))
    tracker.setDetectionLabelsToTrack([TRACKER_PERSON_LABEL])
    tracker.setTrackerType(TRACKER_TYPE)
    tracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.SMALLEST_ID)
    frames.link(tracker.inputTrackerFrame)
    frames.link(tracker.inputDetectionFrame)
    detections.link(tracker.inputDetections)
    return tracker.out


class TrackerReceiver:
    """The host's end of the tracker without a pose crop: each message's tracklets, with the capture time of the frame
    they were found in, to `emit`. They are numbered as their frame, so a number skipped is a frame without tracklets,
    counted into `drops`."""

    def __init__(self, cam_id: int, drops: DropWarning, emit: TrackletEmit) -> None:
        self.cam_id: int = cam_id
        self.drops: DropWarning = drops
        self._emit: TrackletEmit = emit
        self._clock_offset: float = 0.0
        self._gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} tracklets')

    def open(self, clock_offset: float) -> None:
        """A new pipeline, stamped through the device's `clock_offset`, its messages counted from its first."""
        self._clock_offset = clock_offset
        self._gaps = SequenceGaps(f'cam {self.cam_id} tracklets')

    def tracklets(self, name: str, msg: dai.Tracklets) -> None:
        """The tracklet queue's callback."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        self.drops.add(self._gaps.count(msg.getSequenceNum()))
        self.drops.warn(arrival)
        self._emit([camera_tracklet(t, self.cam_id, timestamp) for t in msg.tracklets], timestamp, arrival, None)
