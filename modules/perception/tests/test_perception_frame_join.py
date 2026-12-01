"""PerceptionFrameJoin: the image, the depth, the poses and the masks of one moment of capture, matched by time,
each moment out once every item it needs is in, whatever it holds, with no timer; without a GPU or a camera."""

import threading
import unittest
from unittest.mock import patch
from typing import cast

import numpy as np
import torch

from modules.perception import (Depth, GpuDepth, GpuImage, PerceptionFrame, PerceptionFrameJoin, PerceptionFrameJoinSettings,
                               Masks, Poses, segmentation)
from modules.perception.perception_frame_join import KEPT
from modules.pose import BBox, Frame, FrameDict, Points2D
from modules.utils import Rect

FRAME: float = 1.0 / 60.0


def image(t: float, cam_id: int = 0) -> GpuImage:
    return GpuImage(cam_id, t, torch.zeros(1), cast(torch.cuda.Event, None))


def depth(t: float, cam_id: int = 0) -> Depth:
    return Depth.of(GpuDepth(cam_id, t, torch.zeros(2, 2), cast(torch.cuda.Event, None)))


def players(t: float, cam_id: int = 0) -> FrameDict:
    return {0: Frame(track_id=0, cam_id=cam_id, timestamp=t, features={BBox: BBox.from_rect(Rect(0.2, 0.2, 0.5, 0.5))})}


def poses(t: float, cam_id: int = 0) -> Poses:
    return Poses.by_camera(players(t, cam_id))[0]


def masks(t: float, cam_id: int = 0) -> Masks:
    """The segmentation's result for the frame captured at `t`, found by the poses it was cut for."""
    return Masks.by_camera(players(t, cam_id), {0: segmentation.Image(mask=torch.full((1,), t), foreground=torch.zeros(1))})[0]


class PerceptionFrameJoinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = PerceptionFrameJoinSettings()
        self.settings.initialize()
        self.join = PerceptionFrameJoin(self.settings, (Depth, Poses, Masks))
        self.frames: list[PerceptionFrame] = []
        self.threads: list[str] = []

        def on_frame(frame: PerceptionFrame) -> None:
            self.frames.append(frame)
            self.threads.append(threading.current_thread().name)
        self.join.add_frame_callback(on_frame)
        self.join.start()

    def tearDown(self) -> None:
        self.join.stop()

    def handed(self) -> list[PerceptionFrame]:
        """The frames handed on once everything submitted is matched."""
        self.join.settle()
        return self.frames

    def moment(self, t: float, asked: bool, cam_id: int = 0) -> None:
        self.join.expect(cam_id, t, asked)
        self.join.submit_image(image(t, cam_id))
        self.join.submit(depth(t, cam_id))

    def test_a_moment_the_models_were_not_asked_for_goes_out_with_its_depth(self) -> None:
        self.join.submit_image(image(1.0))
        self.join.expect(0, 1.0, False)
        self.assertEqual(self.handed(), [])                     # its depth is on its way
        self.join.submit(depth(1.0))
        self.assertEqual(len(self.handed()), 1)
        self.assertNotIn(Poses, self.frames[0])
        self.assertEqual(self.frames[0][Poses].poses, {})       # not carried: reads empty

    def test_a_moment_waits_for_its_ask(self) -> None:
        self.join.submit_image(image(1.0))
        self.join.submit(depth(1.0))
        self.assertEqual(self.handed(), [])
        self.join.expect(0, 1.0, False)
        self.assertEqual(len(self.handed()), 1)

    def test_an_asked_moment_waits_with_no_timer_until_its_results_come(self) -> None:
        self.moment(1.0, True)
        self.join.submit(poses(1.0))
        self.assertEqual(self.handed(), [])                     # its masks are on their way
        self.join.submit(masks(1.0))
        frame = self.handed()[0]
        self.assertEqual((frame[Poses].poses[0].timestamp, float(frame[Masks].masks[0].mask[0])), (1.0, 1.0))

    def test_a_dropped_result_completes_its_moment_with_nan_and_none(self) -> None:
        self.moment(1.0, True)
        self.join.submit(poses(1.0).dropped(), masks(1.0).dropped())
        frame = self.handed()[0]
        self.assertTrue(np.all(np.isnan(frame[Poses].poses[0][Points2D].values)))
        self.assertIsNone(frame[Masks].masks[0].mask)

    def test_a_later_result_of_a_stream_tells_the_moment_its_own_never_comes(self) -> None:
        self.moment(1.0, True)
        self.join.submit(masks(1.0))
        self.moment(1.0 + FRAME, True)
        self.join.submit(poses(1.0 + FRAME), masks(1.0 + FRAME))
        self.assertEqual([f.timestamp for f in self.handed()], [1.0, 1.0 + FRAME])
        self.assertNotIn(Poses, self.frames[0])                 # never came: left out, not an older one in its place
        self.assertIn(Poses, self.frames[1])

    def test_moments_go_out_in_the_order_of_capture(self) -> None:
        self.moment(1.0, True)
        self.moment(1.0 + FRAME, False)                         # ready, but the one before waits
        self.assertEqual(self.handed(), [])
        self.join.submit(poses(1.0), masks(1.0))
        self.assertEqual([f.timestamp for f in self.handed()], [1.0, 1.0 + FRAME])

    def test_a_stage_that_stopped_holds_a_moment_until_kept_wait_behind_it(self) -> None:
        for i in range(KEPT):
            self.moment(1.0 + i * FRAME, True)                  # no model ever answers
        self.assertEqual([f.timestamp for f in self.handed()], [1.0])

    def test_a_depth_frame_that_never_met_its_image_is_let_go_uncounted(self) -> None:
        self.join.submit(depth(1.0))                            # its image was lost upstream
        self.moment(1.0 + FRAME, False)
        frames = self.handed()
        self.assertEqual([f.timestamp for f in frames], [1.0 + FRAME])
        self.assertEqual(frames[0][Depth].timestamp, 1.0 + FRAME)
        self.assertEqual(self.join._stage.dropped, 0)

    def test_an_image_whose_depth_never_came_goes_out_without_it(self) -> None:
        self.moment(1.0 - FRAME, False)                         # the camera's first frame
        self.join.expect(0, 1.0, False)
        self.join.submit_image(image(1.0))
        self.moment(1.0 + FRAME, False)
        self.join.submit(depth(1.0 + 2 * FRAME))                # a later depth: 1.0's never comes
        self.join.submit_image(image(1.0 + 2 * FRAME))
        self.join.expect(0, 1.0 + 2 * FRAME, False)
        self.assertEqual([f.timestamp for f in self.handed()], [1.0 - FRAME, 1.0, 1.0 + FRAME, 1.0 + 2 * FRAME])
        self.assertNotIn(Depth, self.frames[1])

    def test_each_items_latency_shows(self) -> None:
        self.moment(1.0, True)
        self.join.submit(poses(1.0), masks(1.0))
        self.handed()
        self.assertGreater(self.settings.depth_latency, 0.0)
        self.assertGreater(self.settings.pose_latency, 0.0)
        self.assertGreater(self.settings.mask_latency, 0.0)

    def test_a_failed_match_goes_through_again_and_every_moment_goes_out_once(self) -> None:
        """The item is in its stream already when the match fails; its drop puts it there again."""
        match = self.join._match
        for failing in range(4):                                # the ask, the image, the depth, the result
            calls: list[int] = []

            def fail(cam_id: int, calls: list[int] = calls, failing: int = failing) -> list[PerceptionFrame]:
                calls.append(cam_id)
                if len(calls) == failing + 1:
                    raise ValueError("fails")
                return match(cam_id)
            t: float = 1.0 + failing
            with self.subTest(failing=failing), self.assertLogs('modules.utils.stage', 'ERROR'):
                self.join._match = fail
                self.moment(t, True)
                self.join.submit(poses(t), masks(t))
                self.handed()
                self.join._match = match
                self.moment(t + 0.5, True)
                self.join.submit(poses(t + 0.5), masks(t + 0.5))
                self.assertEqual([f.timestamp for f in self.handed()][-2:], [t, t + 0.5])
        self.assertEqual((len(self.frames), self.join._stage.dropped), (8, 4))

    def test_cameras_are_matched_apart(self) -> None:
        self.moment(1.0, False, cam_id=1)
        self.moment(1.0, True, cam_id=0)
        self.assertEqual([f.cam_id for f in self.handed()], [1])

    def test_frames_go_out_on_the_join_thread(self) -> None:
        self.moment(1.0, False)
        self.handed()
        self.assertEqual(self.threads, ['PerceptionFrameJoin'])


class PerceptionFrameJoinLifecycleTest(unittest.TestCase):
    def test_an_item_before_start_is_an_error_and_one_after_stop_is_let_go(self) -> None:
        settings = PerceptionFrameJoinSettings()
        settings.initialize()
        join = PerceptionFrameJoin(settings, (Depth,))
        with self.assertRaises(RuntimeError):
            join.submit_image(image(1.0))
        join.start()
        join.stop()
        join.submit_image(image(1.0))
        join.settle()


class PerceptionFrameTypesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = PerceptionFrameJoinSettings()
        self.settings.initialize()
        self.frames: list[PerceptionFrame] = []

    def make(self, *results) -> PerceptionFrameJoin:
        join = PerceptionFrameJoin(self.settings, results)
        join.add_frame_callback(self.frames.append)
        join.start()
        self.addCleanup(join.stop)
        return join

    def test_without_depth_or_models_the_image_alone_makes_a_frame(self) -> None:
        join = self.make()
        join.submit_image(image(1.0))
        join.settle()
        self.assertEqual([f.timestamp for f in self.frames], [1.0])

    def test_a_type_the_join_was_not_made_with_reads_empty(self) -> None:
        join = self.make(Depth)
        join.submit_image(image(1.0))
        join.submit(depth(1.0))
        join.settle()
        self.assertEqual(self.frames[0][Masks].masks, {})

    def test_a_result_of_another_type_is_an_error(self) -> None:
        join = self.make(Depth)
        with self.assertRaises(ValueError):
            join.submit(poses(1.0))


class PoseSetLatencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = PerceptionFrameJoinSettings()
        self.settings.initialize()
        self.join = PerceptionFrameJoin(self.settings, (Masks,))

    def submit(self, now: float, *cameras: tuple[int, float], points: bool = True) -> None:
        """A pose set handed on at `now`: a player of each camera, captured at its time."""
        features = {Points2D: Points2D.from_xy_arrays(np.full(17, 0.5), np.full(17, 0.5), np.full(17, 0.9, np.float32))} if points else {}
        with patch('modules.perception.perception_frame_join.time.perf_counter', return_value=now):
            self.join.submit_pose_set({i: Frame(i, cam_id, t, features) for i, (cam_id, t) in enumerate(cameras)}, dict(cameras))

    def test_it_is_the_average_and_the_99th_percentile_of_the_worst_camera(self) -> None:
        for n in range(100):
            self.submit(10.0 + n * 0.01, (0, 9.98 + n * 0.01), (1, 9.96 + n * 0.01 - (0.06 if n == 50 else 0.0)))
        self.join.update(11.0)
        self.assertEqual(self.settings.pose_set_latency, 41)
        self.assertGreaterEqual(self.settings.pose_set_latency_p99, 40)

    def test_nobody_or_no_points_adds_none(self) -> None:
        self.join.submit_pose_set({}, {0: 9.0})
        self.submit(10.0, (0, 9.0), points=False)
        self.join.update(10.0)
        self.assertEqual((self.settings.pose_set_latency, self.settings.pose_set_latency_p99), (0, 0))

    def test_no_frame_waits_for_a_pose_set(self) -> None:
        frames: list = []
        self.join.add_frame_callback(frames.append)
        self.join.start()
        try:
            self.join.submit_image(image(1.0))
            self.join.expect(0, 1.0, False)
            self.join.settle()
        finally:
            self.join.stop()
        self.assertEqual(len(frames), 1)


if __name__ == '__main__':
    unittest.main()
