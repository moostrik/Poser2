"""The held board: the board's own values until it is held, then those of that moment, for whatever is asked."""

import unittest
from enum import IntEnum
from typing import cast

import numpy as np

from modules.perception import PerceptionFrame
from modules.pose import AngleMotion, Angles, BaseFeature, FeatureWindow, Frame

from .. import CameraTrackletStoreMixin, FrameStoreMixin, HeldBoard, PerceptionFrameStoreMixin, TimeSeriesStoreMixin, \
    TrackletStoreMixin, WindowStoreMixin


class Stage(IntEnum):
    RAW = 0
    LERP = 1


class Series(IntEnum):
    A = 0


class _Board(FrameStoreMixin, WindowStoreMixin, PerceptionFrameStoreMixin, CameraTrackletStoreMixin,
             TrackletStoreMixin[None], TimeSeriesStoreMixin):
    def __init__(self) -> None:
        for mixin in _Board.__bases__:
            mixin.__init__(self)


class _Source:
    """Gives a new window at each read, as a window tracker does."""
    def get_window(self, feature_type: type[BaseFeature], track_id: int) -> FeatureWindow | None:
        return cast(FeatureWindow, object())


class _PerceptionFrame:
    cam_id = 0
    timestamp = 1.0


def pose(timestamp: float) -> Frame:
    return Frame(track_id=0, cam_id=0, timestamp=timestamp)


class HeldBoardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.board = _Board()
        self.held = HeldBoard(self.board, Stage, [Angles, AngleMotion], 1)
        for stage in Stage:
            self.board.set_frames(stage, {0: pose(1.0)})
            self.board.set_window_source(stage, _Source())

    def test_until_held_it_gives_the_board_s_values(self) -> None:
        self.board.set_frames(Stage.RAW, {0: pose(2.0)})
        self.assertIs(self.held.get_frames(Stage.RAW), self.board.get_frames(Stage.RAW))
        self.assertIs(self.held.get_frame(Stage.RAW, 0), self.board.get_frame(Stage.RAW, 0))

    def test_every_stage_stays_as_it_was_also_when_first_read_later(self) -> None:
        before = {stage: self.board.get_frames(stage) for stage in Stage}
        self.held.set_held(True)
        for stage in Stage:
            self.board.set_frames(stage, {0: pose(2.0)})
        self.held.set_held(True)        # the tick after: the hold goes on as it began
        for stage in Stage:
            self.assertIs(self.held.get_frames(stage), before[stage])
            self.assertIs(self.held.get_frame(stage, 0), before[stage][0])
        self.assertIsNone(self.held.get_frame(Stage.RAW, 1))

    def test_let_go_it_gives_the_newest(self) -> None:
        self.held.set_held(True)
        self.board.set_frames(Stage.RAW, {})
        self.held.set_held(False)
        self.assertEqual(self.held.get_frames(Stage.RAW), {})

    def test_a_window_of_any_feature_is_one_and_the_same(self) -> None:
        self.held.set_held(True)
        for feature in (Angles, AngleMotion):
            window = self.held.get_window(Stage.LERP, 0, feature)
            self.assertIsNotNone(window)
            self.assertIs(self.held.get_window(Stage.LERP, 0, feature), window)

    def test_the_tracklets_stay(self) -> None:
        players = self.board.get_tracklets()
        self.held.set_held(True)
        self.board.set_tracklets({})
        self.assertIs(self.held.get_tracklets(), players)
        self.assertIsNone(self.held.get_camera_tracklets(0))

    def test_the_time_series_stay_at_any_window(self) -> None:
        for t in (1.0, 2.0, 3.0):
            self.board.set_time_sample(Series.A, t, t)
        self.held.set_held(True)
        self.board.set_time_sample(Series.A, 4.0, 4.0)
        for window, expected in ((10.0, [1.0, 2.0, 3.0]), (1.0, [2.0, 3.0])):
            end, series = self.held.get_time_series(window)
            self.assertEqual(end, 3.0)
            np.testing.assert_array_equal(series[Series.A][1], expected)

    def test_frames_that_come_in_during_a_hold_are_dropped(self) -> None:
        frame = cast(PerceptionFrame, _PerceptionFrame())
        self.held.set_held(True)
        self.board.set_perception_frame(frame)
        self.assertEqual(self.held.take_perception_frames(0), [])
        self.held.set_held(False)
        self.assertEqual(self.held.take_perception_frames(0), [])
        self.board.set_perception_frame(frame)
        self.assertEqual(self.held.take_perception_frames(0), [frame])


if __name__ == '__main__':
    unittest.main()
