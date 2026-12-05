"""The camera's box around a pose's points: all of those with a score, and none without any; its source runs on its
own, as the crop Script runs it."""

import inspect
import unittest

from modules.camera.oak4.stages.pose_box import pose_box


class PoseBoxTest(unittest.TestCase):
    def test_it_is_around_every_point_with_a_score(self) -> None:
        points = [(0.5, 0.2, 0.9), (0.3, 0.6, 0.01), (0.7, 0.9, 0.5), (-1.0, -1.0, 0.0)]
        self.assertEqual(pose_box(points), (0.3, 0.2, 0.7, 0.9))

    def test_a_pose_without_a_point_has_none(self) -> None:
        self.assertIsNone(pose_box([(float('nan'), float('nan'), 0.0)] * 17))

    def test_points_on_one_spot_span_none(self) -> None:
        self.assertIsNone(pose_box([(0.5, 0.5, 0.9)] * 17))

    def test_its_source_runs_on_its_own(self) -> None:
        scope: dict = {}
        exec(inspect.getsource(pose_box), scope)
        self.assertEqual(scope['pose_box']([(0.5, 0.2, 0.9), (0.7, 0.9, 0.5)]), (0.5, 0.2, 0.7, 0.9))


if __name__ == '__main__':
    unittest.main()
