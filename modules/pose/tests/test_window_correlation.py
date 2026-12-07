"""Tests for WindowCorrelation's pairwise computation on windows built the way the app builds them (WindowNode)."""

import math
import unittest

import numpy as np

from modules.pose.analytics import WindowCorrelation, WindowCorrelationSettings
from modules.pose.features import AngleLandmark, Angles, LeaderScore, Similarity
from modules.pose.frame import FeatureWindow
from modules.pose.window import WindowNode, WindowNodeSettings

from ._builders import NUM_POSES, frame

T = 20
F = len(AngleLandmark)
KNEE = AngleLandmark.left_knee


def _window(per_frame: list[np.ndarray], size: int = T) -> FeatureWindow:
    """Feed per-frame angle arrays (NaN = missing joint) through a WindowNode and return its last window."""
    settings = WindowNodeSettings()
    settings.window_size = size
    node = WindowNode(Angles, settings)
    for values in per_frame:
        v = values.astype(np.float32)
        s = np.where(np.isnan(v), 0.0, 1.0).astype(np.float32)
        node.set(frame(features={Angles: Angles(v, s)}))
    return node.get_window()


def _wave(frames: int = T) -> list[np.ndarray]:
    """Every joint swings 0.5 rad around 0, each with its own phase: well above the minimum variance."""
    phases = np.arange(F)
    return [0.5 * np.sin(2.0 * np.pi * t / 10.0 + phases) for t in range(frames)]


def _correlation() -> WindowCorrelation:
    settings = WindowCorrelationSettings()
    settings.window_length = T / settings.input_frequency
    return WindowCorrelation(NUM_POSES, settings)


class WindowCorrelationTest(unittest.TestCase):
    def test_window_counts_in_seconds(self) -> None:
        for rate in (25.0, 30.0):
            with self.subTest(rate=rate):
                settings = WindowCorrelationSettings()
                settings.input_frequency = rate
                self.assertEqual(WindowCorrelation(NUM_POSES, settings).frames(1.0), int(rate))

    def test_fewer_than_two_tracks_gives_nothing(self) -> None:
        self.assertEqual(_correlation()._process({0: _window(_wave())}), ({}, {}))

    def test_identical_movement_is_fully_correlated_and_synchronised(self) -> None:
        sim, lead = _correlation()._process({0: _window(_wave()), 1: _window(_wave())})
        for i, j in ((0, 1), (1, 0)):
            with self.subTest(pair=(i, j)):
                self.assertAlmostEqual(sim[i][j], 1.0, places=4)
                self.assertAlmostEqual(sim[i].get_score(j), 1.0, places=5)
                self.assertAlmostEqual(lead[i][j], 0.5, places=5)       # 0.5 is no lag

    def test_outputs_are_contract_valid_features(self) -> None:
        hidden = _wave()
        for values in hidden:
            values[KNEE] = np.nan
        sim, lead = _correlation()._process({0: _window(_wave()), 1: _window(hidden), 2: _window(_wave()[:3])})
        for feature in (*sim.values(), *lead.values()):
            ok, err = feature.validate()
            self.assertTrue(ok, err)
        self.assertIsInstance(sim[0], Similarity)
        self.assertIsInstance(lead[0], LeaderScore)

    def test_values_are_indexed_by_track_id_and_self_is_empty(self) -> None:
        sim, _ = _correlation()._process({1: _window(_wave()), 3: _window(_wave())})
        self.assertEqual(set(sim), {1, 3})
        row = sim[1]
        self.assertFalse(math.isnan(row[3]))
        for other in (0, 1, 2):
            self.assertTrue(math.isnan(row[other]), other)
            self.assertEqual(row.get_score(other), 0.0)

    def test_hidden_joint_is_left_out_not_counted_as_still(self) -> None:
        # Track 0's knee swings around 1.5 rad; track 1's knee is hidden. WindowNode stores a missing joint as
        # 0.0 and marks it only in the mask: read as a still knee at 0 rad it would pull the pair down. Left
        # out, the other joints move alike and the pair is fully correlated.
        raised = _wave()
        hidden = _wave()
        for values in raised:
            values[KNEE] += 1.5
        for values in hidden:
            values[KNEE] = np.nan
        still = [v.copy() for v in hidden]
        for values in still:
            values[KNEE] = 0.0

        correlation = _correlation()
        sim_hidden, _ = correlation._process({0: _window(raised), 1: _window(hidden)})
        sim_still, _ = correlation._process({0: _window(raised), 1: _window(still)})
        for i, j in ((0, 1), (1, 0)):
            with self.subTest(pair=(i, j)):
                self.assertAlmostEqual(sim_hidden[i][j], 1.0, places=4)
                self.assertAlmostEqual(sim_hidden[i].get_score(j), 1.0, places=5)
                self.assertLess(sim_still[i][j], 0.5)

    def test_absent_player_is_left_out(self) -> None:
        # Track 1 is in the frame without a single angle over the window: nothing to read. The pair is NaN
        # with score 0, not a similarity of 0.
        absent = [np.full(F, np.nan) for _ in range(T)]
        sim, _ = _correlation()._process({0: _window(_wave()), 1: _window(absent), 2: _window(_wave())})
        for i, j in ((0, 1), (1, 0), (2, 1), (1, 2)):
            with self.subTest(pair=(i, j)):
                self.assertTrue(math.isnan(sim[i][j]))
                self.assertEqual(sim[i].get_score(j), 0.0)
        self.assertAlmostEqual(sim[0][2], 1.0, places=4)                # the pair that is there still reads

    def test_unfilled_window_slots_are_not_still_frames(self) -> None:
        # Track 1 has only 3 frames; its unfilled slots hold 0.0 in the buffer and are marked in the mask.
        sim, _ = _correlation()._process({0: _window(_wave()), 1: _window(_wave(3))})
        self.assertTrue(math.isnan(sim[0][1]))
        self.assertEqual(sim[0].get_score(1), 0.0)


if __name__ == "__main__":
    unittest.main()
