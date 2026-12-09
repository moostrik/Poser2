"""PoseTrackCodec: the poses of an image set as a recording's line track, one sample per camera of its capture times,
a row per pose: its `track_id`, its box and its points in it, five decimals, empty where missing (`pose_row`); played
back as the camera's poses (`CameraPoses`), the points in the frame."""

import time
from typing import Any

import numpy as np

from modules.camera import CameraPose, CameraPoses
from modules.pose import BBox, FrameDict, PointLandmark, Points2D
from modules.recording import Capture, CaptureRole, LineSample, Picture, Row, Sample, TrackHeader, line_header, read_float, \
    read_int
from modules.utils import Rect

POSES_TRACK: str = 'poses'

BOX_COLUMNS: tuple[str, ...] = ('box_x', 'box_y', 'box_width', 'box_height')
POINT_COLUMNS: tuple[str, ...] = tuple(f'{point.name}_{part}' for point in PointLandmark for part in ('x', 'y', 'score'))
POSE_COLUMNS: tuple[str, ...] = ('track_id', *BOX_COLUMNS, *POINT_COLUMNS)
DECIMALS: int = 5

# An image set's poses and its capture time by camera, as the pose set callback hands them; None for a set not run.
PoseItem = tuple[FrameDict | None, dict[int, float]]


def pose_row(track_id: int, box: np.ndarray, points: np.ndarray) -> Row:
    """A pose's row: its box (x, y, width, height) and its points in it, (17, 3) x, y and score, at five decimals,
    NaN where missing."""
    numbers: list[float] = np.round(np.concatenate((np.ravel(box), np.ravel(points))).astype(np.float64), DECIMALS).tolist()
    return {'track_id': track_id, **dict(zip((*BOX_COLUMNS, *POINT_COLUMNS), numbers))}


class PoseTrackCodec:
    """See the module docstring. A line that follows the capture; a camera of the set with nobody in it has a sample
    without rows."""

    def __init__(self) -> None:
        self._headers: list[TrackHeader] = [line_header(POSES_TRACK, CaptureRole.FOLLOWS, POSE_COLUMNS)]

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

    def encode(self, sample: Sample) -> dict[str, Picture | list[Row]]:
        cam_id, frames = sample.item
        rows: list[Row] = []
        for track_id, frame in frames.items():
            if frame.cam_id != cam_id:
                continue
            points: Points2D = frame[Points2D]
            rect: Rect = frame[BBox].to_rect()
            rows.append(pose_row(track_id, np.array([rect.x, rect.y, rect.width, rect.height]),
                                 np.column_stack((points.values, points.scores))))
        return {POSES_TRACK: rows}

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]:
        return {}

    def decode(self, capture: Capture) -> list[CameraPoses]:
        """The capture's poses as the camera's, stamped with the capture: the points, recorded in their box, in the
        frame; one whose box was missing without. None where none came."""
        sample: LineSample | None = capture.lines.get(POSES_TRACK)
        if sample is None:
            return []
        found: list[CameraPose] = []
        for row in sample.rows:
            box: np.ndarray = np.array([read_float(row.get(column)) for column in BOX_COLUMNS], dtype=np.float32)
            points: np.ndarray = np.array([read_float(row.get(column)) for column in POINT_COLUMNS], dtype=np.float32).reshape(-1, 3)
            missing: bool = bool(np.isnan(box).any())
            points[:, :2] = points[:, :2] * box[2:] + box[:2]
            found.append(CameraPose(read_int(row.get('track_id')), points, None if missing else Rect(*(float(v) for v in box))))
        return [CameraPoses(capture.cam_id, capture.timestamp, found, straightened=True)]
