"""PerceptionFrameJoin: the image, the depth, the poses and the masks of one moment of capture, matched by time,
each moment out once every item it needs is in, whatever it holds, with no timer; without a GPU or a camera."""

import threading
import unittest
from typing import cast

import numpy as np
import torch

from modules.camera import CameraMasks, NO_SLOT
from modules.perception import (Depth, FrameMasks, GpuDepth, GpuImage, PerceptionFrame, PerceptionFrameJoin,
                               PerceptionFrameJoinSettings, Masks, Poses, segmentation)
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
    return Poses.by_camera(players(t, cam_id), {cam_id: t})[0]


def masks(t: float, cam_id: int = 0) -> Masks:
    """The segmentation's result for the frame captured at `t`, found by the poses it was cut for."""
    return Masks.by_camera(players(t, cam_id), {0: segmentation.Image(mask=torch.full((1,), t), foreground=torch.zeros(1))}, {cam_id: t})[0]


def not_run(t: float, cam_id: int = 0) -> tuple[Poses, Masks]:
    """The models' results for the frame captured at `t` where they did not run on it."""
    return Poses.by_camera(None, {cam_id: t})[0], Masks.by_camera(None, {}, {cam_id: t})[0]


def nobody(t: float, cam_id: int = 0) -> tuple[Poses, Masks]:
    """The models' results for the frame captured at `t` with nobody in it."""
    return Poses.by_camera({}, {cam_id: t})[0], Masks.by_camera({}, {}, {cam_id: t})[0]


def camera_masks(t: float, cam_id: int = 0) -> CameraMasks:
    """The camera's masks of the frame captured at `t`: player 1 at the top right, the rest nobody."""
    return CameraMasks(cam_id, t, np.array([[NO_SLOT, 1], [NO_SLOT, NO_SLOT]], np.uint8), frozenset({1}), straightened=True)


class PerceptionFrameJoinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = PerceptionFrameJoinSettings()
        self.settings.initialize()
        self.join = PerceptionFrameJoin(self.settings, (Depth, Poses, Masks), 2)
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

    def moment(self, t: float, cam_id: int = 0) -> None:
        self.join.submit_image(image(t, cam_id))
        self.join.submit(depth(t, cam_id))

    def test_a_moment_its_models_did_not_run_on_goes_out_with_their_results_none(self) -> None:
        self.join.submit_image(image(1.0))
        self.join.submit(*not_run(1.0))
        self.assertEqual(self.handed(), [])                     # its depth is on its way
        self.join.submit(depth(1.0))
        self.assertEqual(len(self.handed()), 1)
        self.assertEqual((self.frames[0][Poses].poses, self.frames[0][Masks].masks), (None, None))

    def test_a_moment_with_nobody_in_it_waits_for_its_empty_results(self) -> None:
        self.moment(1.0)
        self.assertEqual(self.handed(), [])
        self.join.submit(*nobody(1.0))
        self.assertEqual(len(self.handed()), 1)
        self.assertEqual((self.frames[0][Poses].poses, self.frames[0][Masks].masks), ({}, {}))

    def test_a_moment_waits_with_no_timer_until_its_results_come(self) -> None:
        self.moment(1.0)
        self.join.submit(poses(1.0))
        self.assertEqual(self.handed(), [])                     # its masks are on their way
        self.join.submit(masks(1.0))
        frame = self.handed()[0]
        self.assertEqual((frame[Poses].poses[0].timestamp, float(frame[Masks].masks[0].mask[0])), (1.0, 1.0))

    def test_a_dropped_result_completes_its_moment_with_nan_and_none(self) -> None:
        self.moment(1.0)
        self.join.submit(poses(1.0).dropped(), masks(1.0).dropped())
        frame = self.handed()[0]
        self.assertTrue(np.all(np.isnan(frame[Poses].poses[0][Points2D].values)))
        self.assertIsNone(frame[Masks].masks[0].mask)

    def test_a_later_result_of_a_stream_tells_the_moment_its_own_never_comes(self) -> None:
        self.moment(1.0)
        self.join.submit(masks(1.0))
        self.moment(1.0 + FRAME)
        self.join.submit(poses(1.0 + FRAME), masks(1.0 + FRAME))
        self.assertEqual([f.timestamp for f in self.handed()], [1.0, 1.0 + FRAME])
        self.assertNotIn(Poses, self.frames[0])                 # never came: left out, not an older one in its place
        self.assertIn(Poses, self.frames[1])

    def test_moments_go_out_in_the_order_of_capture(self) -> None:
        self.moment(1.0)
        self.join.submit(poses(1.0))
        self.moment(1.0 + FRAME)
        self.join.submit(poses(1.0 + FRAME))
        self.assertEqual(self.handed(), [])                     # both wait for their masks
        self.join.submit(masks(1.0 + FRAME))                    # the newer one's first: 1.0's never comes
        self.assertEqual([f.timestamp for f in self.handed()], [1.0, 1.0 + FRAME])

    def test_a_stage_that_stopped_holds_a_moment_until_kept_wait_behind_it(self) -> None:
        for i in range(KEPT):
            self.moment(1.0 + i * FRAME)                        # no model ever answers
        self.assertEqual([f.timestamp for f in self.handed()], [1.0])

    def test_a_depth_frame_that_never_met_its_image_is_let_go_uncounted(self) -> None:
        self.join.submit(depth(1.0))                            # its image was lost upstream
        self.moment(1.0 + FRAME)
        self.join.submit(*not_run(1.0 + FRAME))
        frames = self.handed()
        self.assertEqual([f.timestamp for f in frames], [1.0 + FRAME])
        self.assertEqual(frames[0][Depth].timestamp, 1.0 + FRAME)
        self.assertEqual(self.join._stage.dropped, 0)

    def test_an_image_whose_depth_never_came_goes_out_without_it(self) -> None:
        for t in (1.0 - FRAME, 1.0, 1.0 + FRAME, 1.0 + 2 * FRAME):
            self.join.submit(*not_run(t))
        self.moment(1.0 - FRAME)                                # the camera's first frame
        self.join.submit_image(image(1.0))
        self.moment(1.0 + FRAME)
        self.join.submit(depth(1.0 + 2 * FRAME))                # a later depth: 1.0's never comes
        self.join.submit_image(image(1.0 + 2 * FRAME))
        self.assertEqual([f.timestamp for f in self.handed()], [1.0 - FRAME, 1.0, 1.0 + FRAME, 1.0 + 2 * FRAME])
        self.assertNotIn(Depth, self.frames[1])

    def test_a_failed_match_goes_through_again_and_every_moment_goes_out_once(self) -> None:
        """The item is in its stream already when the match fails; its drop puts it there again."""
        match = self.join._match
        for failing in range(4):                                # the image, the depth, the poses, the masks
            calls: list[int] = []

            def fail(cam_id: int, calls: list[int] = calls, failing: int = failing) -> list[PerceptionFrame]:
                calls.append(cam_id)
                if len(calls) == failing + 1:
                    raise ValueError("fails")
                return match(cam_id)
            t: float = 1.0 + failing
            with self.subTest(failing=failing), self.assertLogs('modules.utils.stage', 'ERROR'):
                self.join._match = fail
                self.moment(t)
                self.join.submit(poses(t), masks(t))
                self.handed()
                self.join._match = match
                self.moment(t + 0.5)
                self.join.submit(poses(t + 0.5), masks(t + 0.5))
                self.assertEqual([f.timestamp for f in self.handed()][-2:], [t, t + 0.5])
        self.assertEqual((len(self.frames), self.join._stage.dropped), (8, 4))

    def test_cameras_are_matched_apart(self) -> None:
        self.moment(1.0, cam_id=1)
        self.join.submit(*not_run(1.0, cam_id=1))
        self.moment(1.0, cam_id=0)
        self.assertEqual([f.cam_id for f in self.handed()], [1])

    def test_frames_go_out_on_the_join_thread(self) -> None:
        self.moment(1.0)
        self.join.submit(*not_run(1.0))
        self.handed()
        self.assertEqual(self.threads, ['PerceptionFrameJoin'])


class PerceptionFrameJoinLifecycleTest(unittest.TestCase):
    def test_an_item_before_start_is_an_error_and_one_after_stop_is_let_go(self) -> None:
        settings = PerceptionFrameJoinSettings()
        settings.initialize()
        join = PerceptionFrameJoin(settings, (Depth,), 2)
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
        join = PerceptionFrameJoin(self.settings, results, 2)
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

    def test_the_cameras_masks_come_for_every_image_and_its_moment_waits_for_them(self) -> None:
        join = self.make(FrameMasks)
        join.submit_image(image(1.0))
        join.settle()
        self.assertEqual(self.frames, [])                       # its masks are on their way
        join.submit(FrameMasks.of(camera_masks(1.0)))
        join.submit_image(image(2.0))
        join.submit(FrameMasks.of(camera_masks(3.0)))          # the detector skipped 2.0: a later one says so
        join.settle()
        self.assertEqual([f.timestamp for f in self.frames], [1.0, 2.0])
        self.assertEqual((FrameMasks in self.frames[0], FrameMasks in self.frames[1]), (True, False))

    def test_a_dropped_frame_mask_has_no_image(self) -> None:
        self.assertIsNone(FrameMasks.of(camera_masks(1.0)).dropped().image)


class FrameMasksTest(unittest.TestCase):
    def test_a_players_mask_is_where_its_slot_is(self) -> None:
        masks = FrameMasks.of(camera_masks(1.0))
        mask = masks.mask(1)
        assert mask is not None
        self.assertEqual((mask.dtype, mask.tolist()), (np.uint8, [[0, 255], [0, 0]]))
        self.assertIsNone(masks.mask(2))                        # not found in the frame
        self.assertIsNone(FrameMasks(0, 1.0).mask(1))           # no mask


if __name__ == '__main__':
    unittest.main()
