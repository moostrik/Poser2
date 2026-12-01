"""`nv12_to_rgb`: the colors the camera's NV12 frame stands for, on plain CPU tensors. The serial uploader's hand-off:
the camera's thread only queues, the uploader's thread hands each frame on in order, with its snapshot, and a full
queue drops the oldest of its kind (on a CUDA install). `ImageUpload`: a stack uploaded at once gives each image as
one by one does."""

import threading
import time
import unittest

import numpy as np
import torch

from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, FrameType, TrackingStatus, rotation_reprojection, \
    straight_image
from modules.utils import Rect
from modules.inference.tests.wait import FailingStream, wait_for

from .. import GpuDepth, GpuImage, ImageSnapshot, ImageUpload, SerialUploader, SerialUploaderSettings
from ..image_upload import nv12_to_rgb
from .test_map_mesh import shifted
from ..serial_uploader import QUEUED


def _plain(y: int, u: int, v: int) -> torch.Tensor:
    """A 2x2 frame of one color as RGB in 0..255."""
    luma = torch.full((2, 2), y, dtype=torch.uint8)
    chroma = torch.tensor([[u, v]], dtype=torch.uint8)
    return nv12_to_rgb(luma, chroma) * 255.0


class Nv12ToRgbTest(unittest.TestCase):
    def test_limited_range_black_white_and_grey(self) -> None:
        self.assertTrue(torch.allclose(_plain(16, 128, 128), torch.zeros(3, 2, 2), atol=0.5))
        self.assertTrue(torch.allclose(_plain(235, 128, 128), torch.full((3, 2, 2), 255.0), atol=0.5))

    def test_red_comes_out_red(self) -> None:
        red = _plain(81, 90, 240)       # BT.601 limited-range red
        self.assertTrue(torch.allclose(red[:, 0, 0], torch.tensor([255.0, 0.0, 0.0]), atol=2.0))

    def test_the_chroma_covers_every_pixel_of_its_block(self) -> None:
        luma = torch.full((2, 4), 81, dtype=torch.uint8)
        chroma = torch.tensor([[90, 240, 128, 128]], dtype=torch.uint8)     # red, then gray
        rgb = nv12_to_rgb(luma, chroma)
        self.assertEqual(rgb.shape, (3, 2, 4))
        self.assertGreater(float(rgb[0, 1, 1]), float(rgb[0, 1, 2]))


def _color(timestamp: float, cam_id: int = 0) -> CameraFrame:
    return CameraFrame(cam_id, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), timestamp, straightened=False)


def _depth(timestamp: float, cam_id: int = 0) -> CameraFrame:
    return CameraFrame(cam_id, FrameType.DEPTH, np.zeros((30, 40), np.uint16), timestamp,
                       confidence=np.full((30, 40), 255, np.uint8), straightened=False)


def _tracklet(roi: Rect, timestamp: float) -> CameraTracklet:
    return CameraTracklet(cam_id=0, id=1, status=TrackingStatus.TRACKED, roi=roi, age=1, timestamp=timestamp)


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class HandOffTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = SerialUploader(SerialUploaderSettings())
        self.handed: list[tuple[str, float, str]] = []      # kind, time, the thread it came on
        self.uploader.add_gpu_image_callback(
            lambda image: self.handed.append(('image', image.timestamp, threading.current_thread().name)))
        self.uploader.add_gpu_depth_callback(
            lambda depth: self.handed.append(('depth', depth.timestamp, threading.current_thread().name)))

    def tearDown(self) -> None:
        self.uploader.stop()

    def wait_for(self, count: int) -> None:
        wait_for(lambda: len(self.handed) >= count, 5.0)

    def test_frames_are_handed_on_in_order_on_the_uploader_s_thread(self) -> None:
        self.uploader.start()
        for t in (1.0, 2.0):
            self.uploader.submit_frame(_color(t))
            self.uploader.submit_frame(_depth(t))
        self.wait_for(4)
        self.assertEqual([(kind, t) for kind, t, _ in self.handed], [('image', 1.0), ('depth', 1.0), ('image', 2.0), ('depth', 2.0)])
        self.assertTrue(all(thread == 'SerialUploader' for _, _, thread in self.handed))

    def test_a_frame_before_start_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError):
            self.uploader.submit_frame(_color(1.0))
        self.assertEqual(self.handed, [])

    def test_a_full_queue_drops_the_oldest_of_its_kind_counts_it_and_hands_it_on_with_its_image_none(self) -> None:
        held, go = threading.Event(), threading.Event()

        def hold(image: GpuImage) -> None:          # the first image holds the thread: what comes now waits
            if image.timestamp == -1.0:
                held.set()
                go.wait(5.0)
        self.uploader.add_gpu_image_callback(hold)
        snapshots: list[ImageSnapshot] = []
        self.uploader.add_snapshot_callback(snapshots.append)
        self.uploader.start()
        self.uploader.submit_frame(_color(-1.0))
        self.assertTrue(held.wait(5.0))
        for t in range(QUEUED + 2):
            self.uploader.submit_frame(_color(float(t)))
        self.uploader.submit_frame(_depth(0.5))
        go.set()
        self.wait_for(QUEUED + 2)
        images = [t for kind, t, _ in self.handed if kind == 'image']
        self.assertEqual(images, [-1.0] + [float(t) for t in range(2, QUEUED + 2)])     # the newest QUEUED
        self.assertIn(('depth', 0.5), [(kind, t) for kind, t, _ in self.handed])
        self.assertEqual(self.uploader.settings.dropped, 2)
        self.assertEqual([(timestamps[0], images[0] is None) for images, timestamps, _ in snapshots],      # in their place
                         [(-1.0, False), (0.0, True), (1.0, True)] + [(float(t), False) for t in range(2, QUEUED + 2)])

    def test_the_image_handed_on_is_on_the_gpu_with_its_event(self) -> None:
        images: list[GpuImage] = []
        self.uploader.add_gpu_image_callback(images.append)
        self.uploader.start()
        frame = _color(3.0)
        self.uploader.submit_frame(frame)
        self.wait_for(1)
        images[0].ready.synchronize()
        self.assertTrue(images[0].image.is_cuda)
        self.assertEqual(tuple(images[0].image.shape), (3, 48, 64))
        self.assertIs(images[0].frame, frame)              # the camera frame it was uploaded from

    def test_the_depth_handed_on_is_meters_and_confidence_on_the_gpu_with_its_event(self) -> None:
        depths: list[GpuDepth] = []
        self.uploader.add_gpu_depth_callback(depths.append)
        self.uploader.start()
        frame = _depth(3.0)
        frame.image[:] = 1500
        unsure = CameraFrame(0, FrameType.DEPTH, frame.image, 4.0, confidence=np.full((30, 40), 51, np.uint8), straightened=False)
        self.uploader.submit_frame(frame)
        self.uploader.submit_frame(unsure)
        self.wait_for(2)
        depths[1].ready.synchronize()
        self.assertTrue(depths[0].depth.is_cuda)
        self.assertEqual(tuple(depths[0].depth.shape), (30, 40, 2))     # no alignment: on the color's view already
        self.assertAlmostEqual(float(depths[0].depth[..., 0].max()), 1.5, places=5)
        self.assertEqual(float(depths[0].depth[..., 1].max()), 1.0)
        self.assertAlmostEqual(float(depths[1].depth[..., 1].max()), 0.2, places=5)

    def test_a_depth_without_a_confidence_is_dropped_in_its_place_counted_and_logged_once(self) -> None:
        depths: list[GpuDepth] = []
        finished: list[GpuDepth] = []
        self.uploader.add_gpu_depth_callback(depths.append)
        self.uploader.add_finished_gpu_depth_callback(finished.append)
        with self.assertLogs('modules.inference.preprocessing.serial_uploader', 'ERROR') as logs:
            self.uploader.start()
            for t in (1.0, 2.0, 3.0, 4.0):
                self.uploader.submit_frame(_depth(t) if t in (1.0, 4.0) else
                                           CameraFrame(0, FrameType.DEPTH, np.zeros((30, 40), np.uint16), t, straightened=False))
                self.wait_for(int(t))
            wait_for(lambda: len(finished) >= 4, 5.0)
        for handed in (depths, finished):
            self.assertEqual([(d.timestamp, d.depth is None) for d in handed],
                             [(1.0, False), (2.0, True), (3.0, True), (4.0, False)])
        self.assertEqual(self.uploader.settings.dropped, 2)
        self.assertEqual(len(logs.output), 1)

    def test_a_failed_item_goes_on_once_as_missing(self) -> None:
        snapshots: list[ImageSnapshot] = []
        depths: list[GpuDepth] = []
        messages: list[CameraTracklets] = []
        self.uploader.add_snapshot_callback(snapshots.append)
        self.uploader.add_gpu_depth_callback(depths.append)
        self.uploader.add_tracklet_callback(messages.append)

        def fail(*_args) -> None:
            raise ValueError("fails")
        self.uploader._upload = fail
        self.uploader._upload_depth = fail
        self.uploader._straightening.straightened = fail    # pyright: ignore[reportAttributeAccessIssue]
        self.uploader.start()
        with self.assertLogs('modules.utils.stage', 'ERROR'):
            self.uploader.submit_frame(_color(1.0))
            self.uploader.submit_frame(_depth(1.0))
            self.uploader.submit_tracklets(CameraTracklets(0, 1.0, [_tracklet(Rect(0.1, 0.2, 0.3, 0.4), 1.0)], straightened=False))
            self.assertTrue(self.uploader._stage.settle())
        self.assertEqual(snapshots, [({0: None}, {0: 1.0}, None)])
        self.assertEqual([(d.timestamp, d.depth) for d in depths], [(1.0, None)])
        self.assertEqual(messages, [CameraTracklets(0, 1.0, [], straightened=True)])
        self.assertEqual(self.uploader.settings.dropped, 3)

    def test_a_failed_wait_for_the_stream_sends_nothing_a_second_time(self) -> None:
        snapshots: list[ImageSnapshot] = []
        finished: list[GpuImage] = []
        finished_depths: list[GpuDepth] = []
        self.uploader.add_snapshot_callback(snapshots.append)
        self.uploader.add_finished_gpu_image_callback(finished.append)
        self.uploader.add_finished_gpu_depth_callback(finished_depths.append)
        self.uploader._stream = FailingStream()
        self.uploader.start()
        with self.assertLogs('modules.inference.preprocessing.serial_uploader', 'ERROR'):
            self.uploader.submit_frame(_color(1.0))
            self.uploader.submit_frame(_depth(1.0))
            self.assertTrue(self.uploader._stage.settle())
        self.assertEqual([(kind, t) for kind, t, _ in self.handed], [('image', 1.0), ('depth', 1.0)])
        self.assertEqual((len(snapshots), finished), (1, []))
        self.assertEqual([(d.timestamp, d.depth) for d in finished_depths], [(1.0, None)])
        self.assertEqual(self.uploader.settings.dropped, 0)

    def test_tracklets_are_straightened_with_their_own_frame(self) -> None:
        handed: list[CameraTracklets] = []
        self.uploader.add_tracklet_callback(handed.append)
        self.uploader.start()
        shift = shifted((64, 48), 0.25)
        self.uploader.submit_frame(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 1.0, reprojection=shift,
                                               straightened=False))
        self.uploader.submit_frame(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 2.0, mirror=True, straightened=False))
        box = Rect(0.1, 0.2, 0.3, 0.4)
        # the frame of 1.0, after the frame of 2.0
        self.uploader.submit_tracklets(CameraTracklets(0, 1.0, [_tracklet(box, 1.0)], straightened=False))
        self.uploader.submit_tracklets(CameraTracklets(0, 2.0, [_tracklet(box, 2.0)], straightened=False))
        end = time.perf_counter() + 5.0
        while len(handed) < 2 and time.perf_counter() < end:
            time.sleep(0.005)
        self.assertAlmostEqual(handed[0].tracklets[0].roi.x, 0.35)       # shifted, not mirrored
        self.assertAlmostEqual(handed[1].tracklets[0].roi.x, 0.6)        # mirrored, not shifted
        self.assertTrue(all(message.straightened for message in handed))

    def test_tracklets_are_turned_and_mirrored_with_their_frame(self) -> None:
        handed: list[CameraTracklets] = []
        self.uploader.add_tracklet_callback(handed.append)
        self.uploader.start()
        self.uploader.submit_frame(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 1.0,
                                               reprojection=rotation_reprojection((64, 48), 90), mirror=True, straightened=False))
        self.uploader.submit_tracklets(CameraTracklets(0, 1.0, [_tracklet(Rect(0.1, 0.2, 0.3, 0.4), 1.0)], straightened=False))
        end = time.perf_counter() + 5.0
        while not handed and time.perf_counter() < end:
            time.sleep(0.005)
        roi = handed[0].tracklets[0].roi
        self.assertAlmostEqual(roi.x, 0.2, places=6)       # rotation 90 and the mirror: a transpose, x the delivered y
        self.assertAlmostEqual(roi.y, 0.1, places=6)

    def test_a_turned_depth_frame_comes_out_at_the_turned_size(self) -> None:
        depths: list[GpuDepth] = []
        self.uploader.add_gpu_depth_callback(depths.append)
        self.uploader.start()
        self.uploader.submit_frame(CameraFrame(0, FrameType.DEPTH, np.full((30, 40), 1500, np.uint16), 1.0,
                                               confidence=np.full((30, 40), 255, np.uint8),
                                               reprojection=rotation_reprojection((40, 30), 90), straightened=False))
        end = time.perf_counter() + 5.0
        while not depths and time.perf_counter() < end:
            time.sleep(0.005)
        assert depths[0].ready is not None and depths[0].depth is not None
        depths[0].ready.synchronize()
        self.assertEqual(tuple(depths[0].depth.shape), (40, 30, 2))

    def test_tracklets_straightened_already_pass_as_they_are(self) -> None:
        handed: list[CameraTracklets] = []
        self.uploader.add_tracklet_callback(handed.append)
        self.uploader.start()
        self.uploader.submit_frame(CameraFrame(0, FrameType.VIDEO, np.zeros((48, 64, 3), np.uint8), 1.0, mirror=True, straightened=False))
        message = CameraTracklets(0, 1.0, [_tracklet(Rect(0.1, 0.2, 0.3, 0.4), 1.0)], straightened=True)
        self.uploader.submit_tracklets(message)
        end = time.perf_counter() + 5.0
        while not handed and time.perf_counter() < end:
            time.sleep(0.005)
        self.assertIs(handed[0], message)

    def test_tracklets_before_their_camera_s_first_frame_go_on_empty_and_are_counted_unless_they_are_straight(self) -> None:
        handed: list[CameraTracklets] = []
        self.uploader.add_tracklet_callback(handed.append)
        self.uploader.start()
        tracklet = _tracklet(Rect(0.1, 0.2, 0.3, 0.4), 1.0)
        for straight in (False, True):
            self.uploader.submit_tracklets(CameraTracklets(0, 1.0, [tracklet], straightened=straight))
        self.assertTrue(self.uploader._stage.settle())
        self.assertEqual([(message.tracklets, message.straightened) for message in handed], [([], True), ([tracklet], True)])
        self.assertEqual(self.uploader.settings.dropped, 1)
        self.assertEqual(self.uploader._early_warning.total, 1)

    def test_each_image_is_handed_on_as_a_snapshot_of_one(self) -> None:
        snapshots: list[ImageSnapshot] = []
        self.uploader.add_snapshot_callback(snapshots.append)
        self.uploader.start()
        self.uploader.submit_frame(_color(1.0))
        self.uploader.submit_frame(_color(2.0))
        self.wait_for(2)
        end = time.perf_counter() + 5.0
        while len(snapshots) < 2 and time.perf_counter() < end:
            time.sleep(0.005)
        first, second = snapshots
        self.assertEqual((first[1], second[1]), ({0: 1.0}, {0: 2.0}))
        self.assertIsNot(second[0][0], first[0][0])                      # each its own image

    def test_stop_ends_the_thread_with_frames_still_queued(self) -> None:
        self.uploader.start()
        for t in range(10):
            self.uploader.submit_frame(_color(float(t)))
        self.uploader.stop()
        thread = self.uploader._stage._thread
        self.assertTrue(thread is None or not thread.is_alive())


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class ImageUploadTest(unittest.TestCase):
    def test_a_stack_gives_each_image_as_one_by_one_does(self) -> None:
        rng = np.random.default_rng(0)
        shift = shifted((64, 48), 0.1)
        frames = [CameraFrame(0, FrameType.VIDEO, rng.integers(0, 255, (48, 64), np.uint8), 1.0, straightened=True),
                  CameraFrame(1, FrameType.VIDEO, rng.integers(0, 255, (48, 64), np.uint8), 1.0, reprojection=shift, straightened=False),
                  CameraFrame(2, FrameType.VIDEO, rng.integers(0, 255, (48, 64), np.uint8), 1.0, mirror=True, straightened=False)]
        stream = torch.cuda.Stream()
        stacked, ready = ImageUpload().upload(frames, stream)
        ready.synchronize()
        single = ImageUpload()
        for frame, image in zip(frames, stacked):
            alone, alone_ready = single.upload([frame], stream)
            alone_ready.synchronize()
            self.assertEqual(tuple(image.shape), (3, 48, 64))
            self.assertTrue(torch.allclose(image.float(), alone[0].float(), atol=1e-3))

    def test_both_paths_turn_and_mirror_as_straight_image_does(self) -> None:
        rng = np.random.default_rng(2)
        bgr = rng.integers(0, 255, (6, 10, 3), np.uint8)
        stream = torch.cuda.Stream()
        upload = ImageUpload()
        for rotation, mirror in ((90, False), (180, True), (270, True), (0, True)):
            frame = CameraFrame(0, FrameType.VIDEO, bgr, 1.0, reprojection=rotation_reprojection((10, 6), rotation), mirror=mirror,
                                straightened=False)
            expected = torch.from_numpy(straight_image(frame)[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0     # RGB CHW
            for kernel in (False, True):
                images, ready = upload.upload([frame], stream, kernel=kernel)
                ready.synchronize()
                self.assertEqual(tuple(images[0].shape), tuple(expected.shape))
                self.assertTrue(torch.allclose(images[0].float().cpu(), expected, atol=1e-3), (rotation, mirror, kernel))

    def test_the_kernel_straightens_and_mirrors_as_the_torch_path_does(self) -> None:
        rng = np.random.default_rng(3)
        shift = shifted((64, 48), 0.1)
        stream = torch.cuda.Stream()
        upload = ImageUpload()
        for image, nv12 in ((rng.integers(0, 255, (48, 64, 3), np.uint8), False), (rng.integers(0, 255, (72, 64), np.uint8), True)):
            for mirror in (False, True):
                for reprojection in (None, shift, rotation_reprojection((64, 48), 90)):
                    frame = CameraFrame(0, FrameType.VIDEO, image, 1.0, nv12=nv12, reprojection=reprojection, mirror=mirror, straightened=False)
                    by_kernel, ready = upload.upload([frame], stream, kernel=True)
                    by_torch, torch_ready = upload.upload([frame], stream, kernel=False)
                    torch_ready.synchronize()
                    self.assertEqual(tuple(by_kernel[0].shape), tuple(by_torch[0].shape))
                    self.assertLessEqual(float((by_kernel[0].float() - by_torch[0].float()).abs().max()), 1.0 / 255.0)

    def test_an_nv12_stack_all_straightened_gives_each_image_as_one_by_one_does(self) -> None:
        rng = np.random.default_rng(1)
        shift = shifted((64, 48), 0.1)
        frames = [CameraFrame(cam, FrameType.VIDEO, rng.integers(0, 255, (72, 64), np.uint8), 1.0, nv12=True,
                              reprojection=shift, mirror=cam == 1, straightened=False) for cam in range(3)]
        stream = torch.cuda.Stream()
        stacked, ready = ImageUpload().upload(frames, stream)
        ready.synchronize()
        single = ImageUpload()
        for frame, image in zip(frames, stacked):
            alone, alone_ready = single.upload([frame], stream)
            alone_ready.synchronize()
            self.assertEqual(tuple(image.shape), (3, 48, 64))
            self.assertTrue(torch.allclose(image.float(), alone[0].float(), atol=1e-3))


if __name__ == '__main__':
    unittest.main()
