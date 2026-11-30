"""The OC-SORT tracker against depthai 3's own OC-SORT (`ObjectTracker.setRunOnHost`, no camera): the same boxes in, the same
ids, statuses, ages and boxes out, run by run. Its two errors (TRACKER_PLAN.md, Open) are kept out of the sequences:
nobody comes back at another height, or is found for one run between two losses."""

import unittest
from datetime import timedelta
from typing import Any

import numpy as np

from modules.tracker import OcSortTracker
from modules.tracker.oc_sort_tracker import FRAME
from modules.utils import Rect

dai: Any = None
try:
    import depthai
    dai = depthai if hasattr(depthai.node.ObjectTracker, 'setRunOnHost') else None
except ImportError:
    pass

Row = tuple[int, str, int, float, float, float, float]
Found = list[tuple[Rect, float]]
RUNS_PER_SECOND: float = 25.0
LIFESPAN: float = 120.5 / RUNS_PER_SECOND     # s, depthai's `trackletMaxLifespan` of 120 runs


def depthai_rows(sequence: list[Found]) -> list[list[Row]]:
    """Depthai's tracklets of each run, in id order."""
    transformation = dai.ImgTransformation(*FRAME, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    rows: list[list[Row]] = []
    with dai.Pipeline(False) as pipeline:
        tracker = pipeline.create(dai.node.ObjectTracker)
        tracker.setRunOnHost(True)
        tracker.setTrackerType(dai.TrackerType.SHORT_TERM_IMAGELESS)
        tracker.setTrackerIdAssignmentPolicy(dai.TrackerIdAssignmentPolicy.SMALLEST_ID)
        tracker.setDetectionLabelsToTrack([0])
        frames, detections = tracker.inputTrackerFrame.createInputQueue(), tracker.inputDetections.createInputQueue()
        out = tracker.out.createOutputQueue()
        pipeline.start()
        for n, found in enumerate(sequence):
            stamp = timedelta(seconds=100 + n / RUNS_PER_SECOND)
            frame, message = dai.ImgFrame(), dai.ImgDetections()
            frame.setCvFrame(np.zeros((FRAME[1], FRAME[0], 3), np.uint8), dai.ImgFrame.Type.BGR888p)
            boxes = []
            for roi, score in found:
                box = dai.ImgDetection()
                box.xmin, box.ymin, box.xmax, box.ymax = roi.x, roi.y, roi.x + roi.width, roi.y + roi.height
                box.confidence, box.label = score, 0
                boxes.append(box)
            message.detections = boxes
            for each in (frame, message):
                each.setTimestamp(stamp)
                each.setSequenceNum(n)
                each.setTransformation(transformation)
            frames.send(frame)
            detections.send(message)
            tracklets = out.get(timedelta(seconds=5))
            rows.append(sorted((t.id, t.status.name, t.age, t.roi.x, t.roi.y, t.roi.width, t.roi.height)
                               for t in tracklets.tracklets))
    return rows


@unittest.skipUnless(dai is not None, 'needs depthai 3')
class ReferenceTest(unittest.TestCase):
    def check(self, sequence: list[Found]) -> None:
        tracker = OcSortTracker(0, LIFESPAN)
        for n, (found, expected) in enumerate(zip(sequence, depthai_rows(sequence), strict=True)):
            out = tracker.update([roi for roi, _ in found], [score for _, score in found], n / RUNS_PER_SECOND)
            self.assertEqual([(t.id, t.status.name, t.age) for t in out], [row[:3] for row in expected], f'run {n}')
            for track, row in zip(out, expected):
                np.testing.assert_allclose(tuple(track.roi), row[3:], atol=1e-3, err_msg=f'run {n}')

    def test_someone_walks_is_lost_and_found(self) -> None:
        walk: list[Found] = [[(Rect(0.1 + 0.007 * i, 0.2, 0.2, 0.6), 0.9)] for i in range(90)]
        self.check([[] if 20 <= i < 28 or 45 <= i < 70 else found for i, found in enumerate(walk)])

    def test_someone_is_lost_for_good_and_another_comes(self) -> None:
        self.check([[(Rect(0.1, 0.2, 0.2, 0.6), 0.9)]] * 10 + [[]] * 130 + [[(Rect(0.5, 0.2, 0.2, 0.6), 0.9)]] * 5)

    def test_a_box_shrinks_and_is_whole_again(self) -> None:
        widths = [(0.2, 0.45)] * 25 + [(0.33, 0.185), (0.19, 0.476)] + [(0.2, 0.45)] * 10
        self.check([[(Rect(x, 0.2, width, 0.6), 0.8)] for x, width in widths])

    def test_two_people_cross(self) -> None:
        self.check([[(Rect(0.1 + 0.01 * i, 0.2, 0.2, 0.6), 0.9), (Rect(0.7 - 0.01 * i, 0.2, 0.2, 0.55), 0.6)]
                    for i in range(60)])

    def test_three_people_with_boxes_missing(self) -> None:
        rng = np.random.default_rng(3)
        for walk in range(3):
            with self.subTest(walk=walk):
                x, speed = rng.uniform(0.05, 0.7, 3), rng.uniform(-0.006, 0.006, 3)
                sequence: list[Found] = []
                for _ in range(200):
                    x = np.clip(x + speed + rng.normal(0.0, 0.003, 3), 0.0, 0.8)
                    sequence.append([(Rect(float(x[n]), 0.15 + 0.05 * n, 0.2, 0.5 + 0.05 * n), float(rng.uniform(0.5, 0.95)))
                                     for n in range(3) if rng.random() > 0.12])
                self.check(sequence)


if __name__ == '__main__':
    unittest.main()
