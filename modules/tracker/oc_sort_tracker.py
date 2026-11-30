"""OcSortTracker: a host person detector's boxes of one camera into the camera's tracklets, by the OAK4's algorithm, OC-SORT,
with depthai's parameters and track life (TRACKER.md, *The OC-SORT tracker*). Adapted from noahcao/OC_SORT and
depthai-core's `OCSTracker`; the notices are in `LICENSE_OC_SORT`.

A run's boxes are matched to the tracks twice: to the boxes the tracks' filters predict (`OcSortFilter`), by overlap and
by how well the way to the box continues the track's (momentum, OCM), and what is left to the last detected boxes of
the tracks left (recovery, OCR). A track hands on its detected box. It is NEW until its third match and REMOVED at its
first miss; then TRACKED, LOST while nothing matches (its last box stands), and REMOVED, reported once, `lost_time`
seconds after its last match. A run without detections, whether the detector found no one or its run was dropped, is
the same to it: nothing matches. Ids are the smallest free ones, one free the run after its REMOVED (`SMALLEST_ID`);
`age` counts the matches.

The filter and the matching work in pixels of `FRAME`, the OAK4's, and the filter steps once a run, as the camera's: not
by capture time. Boxes in and out are fractions of the frame.

It runs on the thread that hands it the detections (the detector's), with no thread of its own, and hands each run's
tracklets on, stamped with the image's capture time and marked straightened, as the detector's images are."""

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from modules.camera import CameraTracklet, CameraTracklets, TrackingStatus, CameraTrackletCallback
from modules.utils import Broadcast, Rect

from .oc_sort_filter import OcSortFilter

LOST_TIME: float = 2.0          # s a lost track is kept; the camera counts frames (`trackletMaxLifespan`, 120)

# depthai 3.12.2's, as the OAK4's tracker runs with them
IOU_THRESHOLD: float = 0.2      # `occlusionRatioThreshold`: a detection and a track overlapping less are never matched
BIRTH_THRESHOLD: int = 3        # `trackletBirthThreshold`: the match that makes a NEW track TRACKED
INERTIA: float = 0.3941737      # the weight of the momentum in the first round
COST_LIMIT: float = 0.01        # the assignment leaves a pair that costs more unmatched
FRAME: tuple[int, int] = (640, 512)     # px, the frame the OAK4's tracker sees, the detector's model input


class Detection(Protocol):
    """What a person detector reports for one image (`modules.inference.person.Detection`)."""
    @property
    def cam_id(self) -> int: ...
    @property
    def timestamp(self) -> float: ...
    @property
    def boxes(self) -> list[Rect]: ...
    @property
    def scores(self) -> list[float]: ...


@dataclass(frozen=True)
class Track:
    id: int
    status: TrackingStatus
    roi: Rect
    age: int


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box of `a` (N, 4) with every box of `b` (M, 4), boxes as
    x0, y0, x1, y1: (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(x1 - x0, 0) * np.maximum(y1 - y0, 0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0).astype(np.float32)


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """The Hungarian assignment of rows to columns of `cost` (N, M) with the least total cost: the
    (row, column) pairs, min(N, M) of them. The O(n^3) shortest augmenting path form."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    transposed: bool = n > m
    if transposed:
        cost = cost.T
        n, m = m, n
    INF = float('inf')
    u = [0.0] * (n + 1)             # potentials
    v = [0.0] * (m + 1)
    way = [0] * (m + 1)
    match = [0] * (m + 1)           # match[column] = row (1-based), 0 = none
    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = match[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                current = float(cost[i0 - 1, j - 1]) - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    pairs: list[tuple[int, int]] = [(match[j] - 1, j - 1) for j in range(1, m + 1) if match[j] > 0]
    if transposed:
        pairs = [(column, row) for row, column in pairs]
    return sorted(pairs)


def assign_within(cost: np.ndarray, limit: float) -> list[tuple[int, int]]:
    """`assign`, with a pair that costs more than `limit` left unmatched."""
    n, m = cost.shape
    padded: np.ndarray = np.full((n + m, n + m), limit / 2)
    padded[n:, m:] = 0.0
    padded[:n, :m] = cost
    return [(row, column) for row, column in assign(padded) if row < n and column < m]


def direction(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The unit vector from the center of the box `start` to that of `end`, boxes (..., 4): (..., 2)."""
    way: np.ndarray = (end[..., :2] + end[..., 2:]) / 2 - (start[..., :2] + start[..., 2:]) / 2
    return way / (np.linalg.norm(way, axis=-1, keepdims=True) + 1e-6)


@dataclass
class _Tracked:
    id: int
    box: np.ndarray                     # the last detected box, px
    roi: Rect                           # the same, as the detector gave it
    timestamp: float                    # the capture time of its last match
    filter: OcSortFilter = field(init=False)
    way: np.ndarray = field(default_factory=lambda: np.zeros(2))    # the direction from the box before its last to its last
    observed: bool = False              # whether `box` counts as a last box: the birth's does not
    age: int = 1                        # the birth run counts
    status: TrackingStatus = TrackingStatus.NEW

    def __post_init__(self) -> None:
        self.filter = OcSortFilter(self.box)

    def match(self, box: np.ndarray, roi: Rect, timestamp: float, birth: int) -> None:
        """A run's box is this track's; a NEW track is TRACKED from its match number `birth`."""
        self.filter.update(box)
        if self.observed:
            self.way = direction(self.box, box)
        self.box, self.roi, self.timestamp, self.observed = box, roi, timestamp, True
        self.age += 1
        if self.status == TrackingStatus.LOST or self.age >= birth:
            self.status = TrackingStatus.TRACKED

    def miss(self) -> None:
        """A run without a box."""
        self.filter.miss()
        self.status = TrackingStatus.REMOVED if self.status == TrackingStatus.NEW else TrackingStatus.LOST


class OcSortTracker:
    """One camera's tracks from a host detector's boxes; see the module docstring."""

    def __init__(self, cam_id: int, lost_time: float = LOST_TIME) -> None:
        self.cam_id: int = cam_id
        self.lost_time: float = lost_time
        self._tracks: list[_Tracked] = []
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='OC-SORT tracklets')

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        """Each run's tracklets of this camera, from the thread that submitted the detection."""
        self._tracklet_callbacks.add_callback(callback)

    def submit_detection(self, detection: Detection) -> None:
        """A detection of this camera (the detector's callback): its tracks, handed on as the camera's tracklets with the
        image's capture time; another camera's is not this one's."""
        if detection.cam_id != self.cam_id:
            return
        timestamp: float = detection.timestamp
        tracklets: list[CameraTracklet] = [
            CameraTracklet(cam_id=self.cam_id, id=t.id, status=t.status, roi=t.roi, age=t.age, timestamp=timestamp)
            for t in self.update(detection.boxes, detection.scores, timestamp)]
        self._tracklet_callbacks(CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets,
                                                 arrival=time.perf_counter(), straightened=True))

    def update(self, rois: list[Rect], scores: list[float], timestamp: float) -> list[Track]:
        """A run's detections in, found on the image captured at `timestamp` (s), the tracks out, in id order; a
        removed track is in the list once more, as REMOVED, and gone the run after."""
        found: list[int] = [n for n, roi in enumerate(rois) if roi.width > 0 and roi.height > 0]
        rois, scores = [rois[n] for n in found], [scores[n] for n in found]
        boxes: np.ndarray = np.array([_to_pixels(roi) for roi in rois]).reshape(-1, 4)
        self._tracks = [t for t in self._tracks if t.status != TrackingStatus.REMOVED]
        predicted: np.ndarray = np.array([t.filter.predict() for t in self._tracks]).reshape(-1, 4)
        tracks, detections = list(range(len(self._tracks))), list(range(len(rois)))

        # round 1: the predicted boxes, with the momentum
        iou: np.ndarray = overlap(predicted, boxes)
        for n, d in _pairs(iou, iou + self._momentum(boxes, np.array(scores))):
            self._tracks[n].match(boxes[d], rois[d], timestamp, BIRTH_THRESHOLD)
            tracks.remove(n)
            detections.remove(d)

        # round 2: the last boxes of what is left; depthai counts a NEW track's matches without its birth here
        last: np.ndarray = np.array([self._tracks[n].box for n in tracks]).reshape(-1, 4)
        iou = overlap(last, boxes[detections])
        iou[[not self._tracks[n].observed for n in tracks]] = 0.0
        rows, columns = list(tracks), list(detections)
        for row, column in _pairs(iou, iou):
            n, d = rows[row], columns[column]
            self._tracks[n].match(boxes[d], rois[d], timestamp, BIRTH_THRESHOLD + 1)
            tracks.remove(n)
            detections.remove(d)

        for n in tracks:
            self._tracks[n].miss()
        for d in detections:
            self._tracks.append(_Tracked(self._free_id(), boxes[d], rois[d], timestamp))
        for track in self._tracks:
            if timestamp - track.timestamp > self.lost_time:
                track.status = TrackingStatus.REMOVED
        return [Track(id=t.id, status=t.status, roi=t.roi, age=t.age) for t in sorted(self._tracks, key=lambda t: t.id)]

    def _momentum(self, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """How well the way from each track's last box to each of `boxes` continues the track's own, weighted: (N, M)."""
        if not len(self._tracks) or not len(boxes):
            return np.zeros((len(self._tracks), len(boxes)))
        last: np.ndarray = np.array([t.box for t in self._tracks])
        ways: np.ndarray = np.array([t.way for t in self._tracks])
        angle: np.ndarray = np.arccos(np.clip(np.sum(ways[:, None] * direction(last[:, None], boxes[None]), axis=-1), -1.0, 1.0))
        observed: np.ndarray = np.array([t.observed for t in self._tracks])
        return (np.pi / 2 - angle) / np.pi * INERTIA * scores * observed[:, None]

    def _free_id(self) -> int:
        taken: set[int] = {t.id for t in self._tracks}
        id: int = 0
        while id in taken:
            id += 1
        return id


def _pairs(iou: np.ndarray, score: np.ndarray) -> list[tuple[int, int]]:
    """The (track, detection) pairs with the highest score in all, of those that overlap enough."""
    if iou.size == 0:
        return []
    return [(n, d) for n, d in assign_within(-score, COST_LIMIT) if iou[n, d] >= IOU_THRESHOLD]


def _to_pixels(roi: Rect) -> tuple[float, float, float, float]:
    width, height = FRAME
    return roi.x * width, roi.y * height, (roi.x + roi.width) * width, (roi.y + roi.height) * height
