"""The pose rate on the panel: a set with points counts once, one without points or anybody not."""

import unittest
from unittest.mock import patch

import numpy as np

from modules.pose import Frame, Points2D
from modules.pose.pipeline import PipelineSpec, PosePipeline, PosePipelineSettings


def pose(track_id: int, with_points: bool) -> Frame:
    points = Points2D.from_xy_arrays(np.full(17, 0.5), np.full(17, 0.5), np.full(17, 0.9, np.float32))
    return Frame(track_id, 0, 1.0, {Points2D: points} if with_points else {})


class PoseRateTest(unittest.TestCase):
    def counted(self, *track_points: bool) -> int:
        """How often a set of players, each with or without points, counts."""
        pipeline = PosePipeline(PosePipelineSettings(), PipelineSpec([]))
        with patch.object(pipeline, '_pose_rate') as rate:
            pipeline._count({i: pose(i, points) for i, points in enumerate(track_points)})
        return rate.processed.call_count

    def test_a_set_with_points_counts_once(self) -> None:
        self.assertEqual(self.counted(True), 1)
        self.assertEqual(self.counted(True, False, True), 1)

    def test_a_set_without_points_does_not_count(self) -> None:
        self.assertEqual(self.counted(False), 0)
        self.assertEqual(self.counted(), 0)


if __name__ == '__main__':
    unittest.main()
