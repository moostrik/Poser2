"""InferenceFrameSync, a join: the image, the depth, the poses and the masks of one moment of capture, matched by time,
each moment out once every item it needs is in, found or missing, with no timer; without a GPU or a camera."""

import threading
import unittest
from typing import cast

import torch

from modules.inference import (Depth, GpuDepth, GpuImage, InferenceFrame, InferenceFrameSync, InferenceFrameSyncSettings,
                               Masks, Poses, segmentation)
from modules.inference.inference_frame_sync import KEPT
from modules.pose import BBox, Frame, FrameDict
from modules.utils import Rect

FRAME: float = 1.0 / 60.0


def image(t: float, cam_id: int = 0) -> GpuImage:
    return GpuImage(cam_id, t, torch.zeros(1), cast(torch.cuda.Event, None))


def depth(t: float, cam_id: int = 0) -> Depth:
    return Depth.of(GpuDepth(cam_id, t, torch.zeros(2, 2), cast(torch.cuda.Event, None)))


def players(t: float, cam_id: int = 0) -> FrameDict:
    return {0: Frame(track_id=0, cam_id=cam_id, timestamp=t, features={BBox: BBox.from_rect(Rect(0.2, 0.2, 0.5, 0.5))})}


def poses(t: float, cam_id: int = 0, missing: bool = False) -> Poses:
    return Poses.by_camera(players(t, cam_id), missing)[0]


def masks(t: float, cam_id: int = 0) -> Masks:
    """The segmentation's result for the frame captured at `t`, found by the poses it was cut for."""
    return Masks.by_camera(players(t, cam_id), {0: segmentation.Image(mask=torch.full((1,), t), foreground=torch.zeros(1))})[0]


class InferenceFrameSyncTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = InferenceFrameSyncSettings()
        self.settings.initialize()
        self.sync = InferenceFrameSync(self.settings, (Depth, Poses, Masks))
        self.frames: list[InferenceFrame] = []
        self.threads: list[str] = []

        def on_frame(frame: InferenceFrame) -> None:
            self.frames.append(frame)
            self.threads.append(threading.current_thread().name)
        self.sync.add_frame_callback(on_frame)
        self.sync.start()

    def tearDown(self) -> None:
        self.sync.stop()

    def handed(self) -> list[InferenceFrame]:
        """The frames handed on once everything submitted is matched."""
        self.sync.settle()
        return self.frames

    def moment(self, t: float, asked: bool, cam_id: int = 0) -> None:
        self.sync.expect(cam_id, t, asked)
        self.sync.submit_image(image(t, cam_id))
        self.sync.submit(depth(t, cam_id))

    def test_a_moment_the_models_were_not_asked_for_goes_out_with_its_depth(self) -> None:
        self.sync.submit_image(image(1.0))
        self.sync.expect(0, 1.0, False)
        self.assertEqual(self.handed(), [])                     # its depth is on its way
        self.sync.submit(depth(1.0005))                         # within the tolerance
        self.assertEqual(len(self.handed()), 1)
        self.assertNotIn(Poses, self.frames[0])
        self.assertEqual(self.frames[0][Poses].poses, {})       # not carried: reads empty

    def test_a_moment_waits_for_its_ask(self) -> None:
        self.sync.submit_image(image(1.0))
        self.sync.submit(depth(1.0))
        self.assertEqual(self.handed(), [])
        self.sync.expect(0, 1.0, False)
        self.assertEqual(len(self.handed()), 1)

    def test_an_asked_moment_waits_with_no_timer_until_its_results_come(self) -> None:
        self.moment(1.0, True)
        self.sync.submit(poses(1.0))
        self.assertEqual(self.handed(), [])                     # its masks are on their way
        self.sync.submit(masks(1.0))
        frame = self.handed()[0]
        self.assertEqual((frame[Poses].poses[0].timestamp, frame[Masks].missing), (1.0, False))

    def test_a_missing_result_completes_its_moment_and_goes_in_marked(self) -> None:
        self.moment(1.0, True)
        self.sync.submit(poses(1.0, missing=True), masks(1.0))
        frame = self.handed()[0]
        self.assertTrue(frame[Poses].missing)
        self.assertEqual(frame[Poses].poses, {})

    def test_a_later_result_of_a_stream_tells_the_moment_its_own_never_comes(self) -> None:
        self.moment(1.0, True)
        self.sync.submit(masks(1.0))
        self.moment(1.0 + FRAME, True)
        self.sync.submit(poses(1.0 + FRAME), masks(1.0 + FRAME))
        self.assertEqual([f.timestamp for f in self.handed()], [1.0, 1.0 + FRAME])
        self.assertNotIn(Poses, self.frames[0])                 # never came: left out, not an older one in its place
        self.assertIn(Poses, self.frames[1])

    def test_moments_go_out_in_the_order_of_capture(self) -> None:
        self.moment(1.0, True)
        self.moment(1.0 + FRAME, False)                         # ready, but the one before waits
        self.assertEqual(self.handed(), [])
        self.sync.submit(poses(1.0), masks(1.0))
        self.assertEqual([f.timestamp for f in self.handed()], [1.0, 1.0 + FRAME])

    def test_a_stage_that_stopped_holds_a_moment_until_kept_wait_behind_it(self) -> None:
        for i in range(KEPT):
            self.moment(1.0 + i * FRAME, True)                  # no model ever answers
        self.assertEqual([f.timestamp for f in self.handed()], [1.0])

    def test_a_depth_frame_that_never_met_its_image_is_a_miss(self) -> None:
        self.sync.submit(depth(1.0))
        self.moment(1.0 + FRAME, False)
        self.handed()
        self.assertEqual(self.settings.misses, 1)

    def test_an_image_whose_depth_never_came_is_left_out_and_counted(self) -> None:
        self.moment(1.0 - FRAME, False)                         # the camera's first frame
        self.sync.expect(0, 1.0, False)
        self.sync.submit_image(image(1.0))
        self.moment(1.0 + FRAME, False)
        self.sync.submit(depth(1.0 + 2 * FRAME))                # a later depth: 1.0's never comes
        self.sync.submit_image(image(1.0 + 2 * FRAME))
        self.sync.expect(0, 1.0 + 2 * FRAME, False)
        self.assertEqual([f.timestamp for f in self.handed()], [1.0 - FRAME, 1.0, 1.0 + FRAME, 1.0 + 2 * FRAME])
        self.assertNotIn(Depth, self.frames[1])

    def test_each_items_latency_shows(self) -> None:
        self.moment(1.0, True)
        self.sync.submit(poses(1.0), masks(1.0))
        self.handed()
        self.assertGreater(self.settings.depth_latency, 0.0)
        self.assertGreater(self.settings.pose_latency, 0.0)
        self.assertGreater(self.settings.mask_latency, 0.0)

    def test_cameras_are_matched_apart(self) -> None:
        self.moment(1.0, False, cam_id=1)
        self.moment(1.0, True, cam_id=0)
        self.assertEqual([f.cam_id for f in self.handed()], [1])

    def test_frames_go_out_on_the_sync_thread(self) -> None:
        self.moment(1.0, False)
        self.handed()
        self.assertEqual(self.threads, ['InferenceFrameSync'])


class InferenceFrameSyncLifecycleTest(unittest.TestCase):
    def test_a_part_before_start_is_an_error_and_one_after_stop_is_let_go(self) -> None:
        settings = InferenceFrameSyncSettings()
        settings.initialize()
        sync = InferenceFrameSync(settings, (Depth,))
        with self.assertRaises(RuntimeError):
            sync.submit_image(image(1.0))
        sync.start()
        sync.stop()
        sync.submit_image(image(1.0))
        sync.settle()


class InferenceFrameTypesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = InferenceFrameSyncSettings()
        self.settings.initialize()
        self.frames: list[InferenceFrame] = []

    def make(self, *results) -> InferenceFrameSync:
        sync = InferenceFrameSync(self.settings, results)
        sync.add_frame_callback(self.frames.append)
        sync.start()
        self.addCleanup(sync.stop)
        return sync

    def test_without_depth_or_models_the_image_alone_makes_a_frame(self) -> None:
        sync = self.make()
        sync.submit_image(image(1.0))
        sync.settle()
        self.assertEqual([f.timestamp for f in self.frames], [1.0])

    def test_a_type_the_sync_was_not_made_with_reads_empty(self) -> None:
        sync = self.make(Depth)
        sync.submit_image(image(1.0))
        sync.submit(depth(1.0))
        sync.settle()
        self.assertEqual(self.frames[0][Masks].masks, {})

    def test_a_result_of_another_type_is_an_error(self) -> None:
        sync = self.make(Depth)
        with self.assertRaises(ValueError):
            sync.submit(poses(1.0))

    def test_a_camera_whose_poses_have_no_masks_is_missing(self) -> None:
        self.assertTrue(Masks.by_camera(players(1.0), {})[0].missing)


if __name__ == '__main__':
    unittest.main()
