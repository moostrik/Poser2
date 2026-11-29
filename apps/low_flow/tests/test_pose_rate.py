"""The pose rate on the panel: at the RAW stage a set with points counts once, one without points or anybody not."""

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import numpy as np

from apps.low_flow.main import LowFlowMain
from apps.low_flow.series import Series
from modules.pose import Frame, Points2D


def pose(track_id: int, with_points: bool) -> Frame:
    points = Points2D.from_xy_arrays(np.full(17, 0.5), np.full(17, 0.5), np.full(17, 0.9, np.float32))
    return Frame(track_id, 0, 1.0, {Points2D: points} if with_points else {})


class PoseRateTest(unittest.TestCase):
    def counted(self, series: Series, *track_points: bool) -> int:
        """How often a set of players, each with or without points, counts."""
        app = SimpleNamespace(pose_rate=MagicMock(), board=MagicMock())
        LowFlowMain._on_pose_frames(cast(LowFlowMain, app), series, {i: pose(i, points) for i, points in enumerate(track_points)})
        return app.pose_rate.processed.call_count

    def test_a_set_with_points_counts_once(self) -> None:
        self.assertEqual(self.counted(Series.POSE_LATENCY_RAW, True), 1)
        self.assertEqual(self.counted(Series.POSE_LATENCY_RAW, True, False, True), 1)

    def test_a_set_without_points_does_not_count(self) -> None:
        self.assertEqual(self.counted(Series.POSE_LATENCY_RAW, False), 0)
        self.assertEqual(self.counted(Series.POSE_LATENCY_RAW), 0)

    def test_another_stage_s_set_does_not_count(self) -> None:
        self.assertEqual(self.counted(Series.POSE_LATENCY_SMOOTH, True), 0)


if __name__ == '__main__':
    unittest.main()
