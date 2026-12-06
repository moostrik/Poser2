"""PoseTrackCodec: the poses of an image set as a recording's line track, one sample per camera of its capture times,
each pose's box and its points in it, five decimals, null where missing; played back as the camera's poses
(`CameraPoses`), the points in the frame."""

import time
from typing import Any

import numpy as np

from modules.camera import CameraPose, CameraPoses
from modules.pose import BBox, FrameDict, Points2D
from modules.recording import Capture, CaptureRole, LineSample, Sample, TrackHeader, line_header
from modules.utils import Rect

POSES_TRACK: str = 'poses'

# An image set's poses and its capture time by camera, as the pose set callback hands them; None for a set not run.
PoseItem = tuple[FrameDict | None, dict[int, float]]


def _numbers(values: np.ndarray) -> list:
    """An array as lists at five decimals, None for a number that is missing."""
    rounded: np.ndarray = np.round(values.astype(np.float64), 5)
    finite: np.ndarray = np.isfinite(rounded)
    if finite.all():
        return rounded.tolist()
    nullable: np.ndarray = rounded.astype(object)
    nullable[~finite] = None
    return nullable.tolist()


def _array(values: list) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in np.ravel(np.array(values, dtype=object))],
                    dtype=np.float32).reshape(np.shape(values))


class PoseTrackCodec:
    """See the module docstring. A line that follows the capture; a camera of the set with nobody in it has an empty
    sample."""

    def __init__(self) -> None:
        self._headers: list[TrackHeader] = [line_header(POSES_TRACK, CaptureRole.FOLLOWS)]

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [(POSES_TRACK,)]

    def samples(self, item: PoseItem) -> list[Sample]:
        """One per camera of the set, handed over now; none for a set not run."""
        frames, timestamps = item
        if frames is None:
            return []
        arrival: float = time.perf_counter()
        return [Sample(cam_id, timestamp, arrival, (POSES_TRACK,), (cam_id, frames)) for cam_id, timestamp in timestamps.items()]

    def encode(self, sample: Sample) -> dict[str, Any]:
        cam_id, frames = sample.item
        poses: dict[str, dict[str, list]] = {}
        for track_id, frame in frames.items():
            if frame.cam_id != cam_id:
                continue
            points: Points2D = frame[Points2D]
            rect: Rect = frame[BBox].to_rect()
            poses[str(track_id)] = {'box': _numbers(np.array([rect.x, rect.y, rect.width, rect.height])),
                                    'points': _numbers(np.column_stack((points.values, points.scores)))}
        return {POSES_TRACK: poses}

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]:
        return {}

    def decode(self, capture: Capture) -> list[CameraPoses]:
        """The capture's poses as the camera's, stamped with the capture: the points, recorded in their box, in the
        frame; one whose box was missing without. None where none came."""
        sample: LineSample | None = capture.lines.get(POSES_TRACK)
        if sample is None:
            return []
        found: list[CameraPose] = []
        for track_id, pose in sample.value.items():
            box: np.ndarray = _array(pose['box'])
            points: np.ndarray = _array(pose['points'])
            missing: bool = bool(np.isnan(box).any())
            points[:, :2] = points[:, :2] * box[2:] + box[:2]
            found.append(CameraPose(int(track_id), points, None if missing else Rect(*(float(v) for v in box))))
        return [CameraPoses(capture.cam_id, capture.timestamp, found, straightened=True)]
