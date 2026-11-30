"""Tests for the OC-SORT tracker: the assignment, the life of a track (NEW, TRACKED, LOST, REMOVED by seconds), ids that
stay with the person and are reused smallest first, the age, the matching (the prediction, the last box, the way after
a loss) and the tracklets handed on with their image's capture time."""

import itertools
import unittest
from dataclasses import dataclass, field

import numpy as np

from modules.camera import CameraTracklets, TrackingStatus
from modules.tracker import OcSortTracker, Track
from modules.tracker.oc_sort_tracker import FRAME, LOST_TIME, assign, assign_within, overlap
from modules.utils import Rect

NEW, TRACKED, LOST, REMOVED = TrackingStatus.NEW, TrackingStatus.TRACKED, TrackingStatus.LOST, TrackingStatus.REMOVED


def person(x: float, y: float = 0.3, w: float = 0.1, h: float = 0.4) -> Rect:
    return Rect(x, y, w, h)


class AssignTest(unittest.TestCase):
    def test_matches_brute_force_on_small_matrices(self) -> None:
        rng = np.random.default_rng(1)
        for n, m in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 3)]:
            for _ in range(20):
                cost = rng.random((n, m))
                pairs = assign(cost)
                k = min(n, m)
                self.assertEqual(len(pairs), k)
                total = sum(cost[r, c] for r, c in pairs)
                best = min(sum(cost[r, c] for r, c in zip(rows, columns))
                           for rows in itertools.permutations(range(n), k)
                           for columns in itertools.permutations(range(m), k))
                self.assertAlmostEqual(total, best, places=9)

    def test_empty(self) -> None:
        self.assertEqual(assign(np.zeros((0, 3))), [])
        self.assertEqual(assign(np.zeros((2, 0))), [])

    def test_a_pair_over_the_limit_is_left(self) -> None:
        self.assertEqual(assign_within(np.array([[-0.5, 1.0], [1.0, 0.02]]), 0.01), [(0, 0)])


class OverlapTest(unittest.TestCase):
    def test_iou(self) -> None:
        a = np.array([[0, 0, 10, 10]], dtype=float)
        b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
        np.testing.assert_allclose(overlap(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


@dataclass(frozen=True)
class Detection:
    cam_id: int
    timestamp: float
    boxes: list[Rect] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)


class Runs:
    """A tracker fed a run at a time, 25 a second."""

    def __init__(self, lost_time: float = LOST_TIME) -> None:
        self.tracker = OcSortTracker(0, lost_time)
        self.count: int = 0

    def update(self, boxes: list[Rect]) -> list[Track]:
        self.count += 1
        return self.tracker.update(boxes, [0.8] * len(boxes), self.count / 25.0)

    def states(self, *boxes: Rect) -> list[tuple[int, TrackingStatus]]:
        return [(t.id, t.status) for t in self.update(list(boxes))]


class LifeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = Runs(lost_time=0.14)            # 3 runs without a match stay LOST, the fourth removes

    def states(self, *boxes: Rect) -> list[tuple[int, TrackingStatus]]:
        return self.runs.states(*boxes)

    def test_a_person_is_new_until_the_third_match_then_tracked_with_one_id(self) -> None:
        self.assertEqual([self.states(person(0.1 + 0.01 * i)) for i in range(4)],
                         [[(0, NEW)], [(0, NEW)], [(0, TRACKED)], [(0, TRACKED)]])
        out = self.runs.update([person(0.14)])
        self.assertEqual(out[0].age, 5)
        self.assertAlmostEqual(out[0].roi.x, 0.14, places=6)      # the measured box, not the filtered one

    def test_a_new_track_is_removed_at_its_first_miss(self) -> None:
        self.states(person(0.1))
        self.states(person(0.1))
        self.assertEqual(self.states(), [(0, REMOVED)])
        self.assertEqual(self.states(person(0.1)), [(0, NEW)])

    def test_age_counts_matches(self) -> None:
        for _ in range(4):
            self.states(person(0.1))
        self.assertEqual([t.age for t in self.runs.update([])], [4])
        self.assertEqual([t.age for t in self.runs.update([person(0.1)])], [5])

    def test_someone_who_leaves_is_lost_then_removed_once_then_gone(self) -> None:
        for _ in range(3):
            self.states(person(0.1), person(0.5))
        out = self.runs.update([person(0.5)])
        self.assertEqual([(t.id, t.status) for t in out], [(0, LOST), (1, TRACKED)])
        np.testing.assert_allclose(tuple(out[0].roi), tuple(person(0.1)))     # the last box stands
        self.states(person(0.5))
        self.assertEqual(self.states(person(0.5)), [(0, LOST), (1, TRACKED)])
        self.assertEqual(self.states(person(0.5)), [(0, REMOVED), (1, TRACKED)])
        self.assertEqual(self.states(person(0.5)), [(1, TRACKED)])

    def test_a_lost_person_who_comes_back_in_time_keeps_the_id(self) -> None:
        for _ in range(3):
            self.states(person(0.1))
        self.states()
        self.states()
        self.assertEqual(self.states(person(0.11)), [(0, TRACKED)])

    def test_an_id_is_free_the_run_after_its_removed(self) -> None:
        self.states(person(0.1), person(0.5))
        self.assertEqual(self.states(person(0.1), person(0.8)), [(0, NEW), (1, REMOVED), (2, NEW)])
        self.assertEqual(self.states(person(0.1), person(0.8), person(0.5)), [(0, TRACKED), (1, NEW), (2, NEW)])

    def test_nobody_is_fine(self) -> None:
        self.assertEqual(self.states(), [])

    def test_a_track_ends_by_time_not_by_runs(self) -> None:
        for n in range(3):
            self.runs.tracker.update([person(0.1)], [0.8], 1.0 + 0.04 * n)
        self.assertEqual(self.runs.tracker.update([], [], 1.2)[0].status, LOST)         # one run, 0.12 s
        self.assertEqual(self.runs.tracker.update([], [], 1.3)[0].status, REMOVED)      # one more run, 0.22 s

    def test_a_box_without_a_size_is_no_detection(self) -> None:
        self.assertEqual(self.states(Rect(0.1, 0.1, 0.0, 0.4)), [])


class MatchTest(unittest.TestCase):
    # The detector's boxes of deep_flow -sim on 20261130-170746_DeepMeasurement, the detector on every other frame, from
    # 14.94 to 15.22 s: the person's box loses its width for three runs, then is whole again
    SHRINK: list[Rect] = [Rect(*box) for box in (
        (0.249, 0.119, 0.407, 0.671), (0.247, 0.119, 0.417, 0.673), (0.243, 0.118, 0.451, 0.669), (0.399, 0.119, 0.300, 0.671),
        (0.399, 0.119, 0.303, 0.672), (0.398, 0.118, 0.185, 0.672), (0.228, 0.117, 0.476, 0.665), (0.225, 0.118, 0.483, 0.669))]

    def test_a_person_whose_box_shrinks_keeps_one_track(self) -> None:
        runs = Runs()
        out = [runs.states(box) for box in self.SHRINK]
        self.assertEqual(out, [[(0, NEW)]] * 2 + [[(0, TRACKED)]] * 6)

    def test_two_people_stay_two_tracks_while_one_shrinks(self) -> None:
        runs = Runs()
        other = person(0.85, w=0.1)
        out = [runs.update([box, other]) for box in self.SHRINK]
        self.assertEqual([[(t.id, t.status) for t in tracks] for tracks in out[2:]], [[(0, TRACKED), (1, TRACKED)]] * 6)
        for box, tracks in zip(self.SHRINK, out):
            self.assertEqual([t.roi for t in tracks], [box, other])

    def test_two_people_keep_their_ids_when_they_pass(self) -> None:
        runs = Runs()
        out: list[Track] = []
        for i in range(30):
            out = runs.update([person(0.2 + 0.01 * i), person(0.6 - 0.01 * i, h=0.5)])
        self.assertEqual([round(t.roi.x, 6) for t in out], [0.49, 0.31])

    def test_a_walker_is_found_where_last_seen_though_the_prediction_moved_on(self) -> None:
        runs = Runs()
        for i in range(10):
            runs.states(person(0.1 + 0.02 * i))
        for _ in range(10):
            runs.states()
        self.assertEqual(runs.states(person(0.28)), [(0, TRACKED)])

    def test_a_box_that_overlaps_neither_is_a_new_track(self) -> None:
        runs = Runs()
        for _ in range(5):
            runs.states(person(0.1))
        self.assertEqual(runs.states(person(0.7)), [(0, LOST), (1, NEW)])

    def test_after_a_loss_the_prediction_is_on_the_person_whichever_way_they_went(self) -> None:
        for dx, dy in ((0.01, 0.0), (0.0, 0.01), (0.0, -0.01), (-0.01, 0.005)):
            with self.subTest(dx=dx, dy=dy):
                runs = Runs()
                for i in range(21):
                    runs.states(*([] if 10 <= i < 20 else [person(0.4 + dx * i, 0.3 + dy * i, w=0.3)]))
                x0, y0, _, _ = runs.tracker._tracks[0].filter.predict()
                np.testing.assert_allclose((x0 / FRAME[0], y0 / FRAME[1]), (0.4 + dx * 21, 0.3 + dy * 21), atol=0.01)


class HandOnTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = OcSortTracker(1, lost_time=1.0)
        self.messages: list[CameraTracklets] = []
        self.tracker.add_tracklet_callback(self.messages.append)

    def test_a_detected_tracklet_carries_its_images_capture_time(self) -> None:
        self.tracker.submit_detection(Detection(1, 12.5, [person(0.1)], [0.8]))
        self.tracker.submit_detection(Detection(0, 12.5, [person(0.1)], [0.8]))      # another camera's
        self.assertEqual(len(self.messages), 1)
        message = self.messages[0]
        self.assertEqual((message.cam_id, message.timestamp, message.straightened), (1, 12.5, True))
        self.assertEqual([(t.cam_id, t.id, t.timestamp) for t in message.tracklets], [(1, 0, 12.5)])

    def test_a_dropped_run_is_a_miss(self) -> None:
        for n in range(3):
            self.tracker.submit_detection(Detection(1, 12.5 + 0.04 * n, [person(0.1)], [0.8]))
        self.tracker.submit_detection(Detection(1, 12.62))
        self.assertEqual([t.status for t in self.messages[-1].tracklets], [LOST])


if __name__ == '__main__':
    unittest.main()
