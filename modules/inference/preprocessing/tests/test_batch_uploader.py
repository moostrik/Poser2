"""The batch uploader: a set in, its images and the set out on its own thread, the oldest whole set dropped beyond
its bound. Runs on a CUDA install."""

import threading
import unittest

import numpy as np
import torch

from modules.camera import CameraFrame, CameraTracklet, CameraTracklets, FrameType, TrackingStatus
from modules.inference.tests.wait import FailingStream, wait_for
from modules.utils import Rect

from .. import BatchUploader, BatchUploaderSettings, GpuImage, ImageSnapshot
from ..batch_uploader import WAITING


def _set(timestamp: float, cams: int = 4) -> dict[int, CameraFrame]:
    """A moment of `cams` mono cameras, each frame stamped `timestamp` plus its camera's offset."""
    return {cam_id: CameraFrame(cam_id, FrameType.VIDEO, np.full((48, 64), cam_id * 10, np.uint8), timestamp + cam_id * 0.001, straightened=False)
            for cam_id in range(cams)}


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class BatchUploaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = BatchUploader(BatchUploaderSettings())
        self.images: list[GpuImage] = []
        self.snapshots: list[tuple[ImageSnapshot, str]] = []
        self.uploader.add_gpu_image_callback(self.images.append)
        self.uploader.add_snapshot_callback(lambda snapshot: self.snapshots.append((snapshot, threading.current_thread().name)))

    def tearDown(self) -> None:
        self.uploader.stop()

    def wait_for(self, count: int) -> None:
        wait_for(lambda: len(self.snapshots) >= count, 5.0)

    def test_a_set_comes_out_as_its_images_and_one_snapshot(self) -> None:
        self.uploader.start()
        self.uploader.submit_set(_set(1.0))
        self.wait_for(1)
        (images, timestamps, ready), thread = self.snapshots[0]
        ready.synchronize()
        self.assertEqual(thread, 'BatchUploader')
        self.assertEqual(sorted(images), [0, 1, 2, 3])
        self.assertAlmostEqual(timestamps[2], 1.002)
        self.assertAlmostEqual(float(images[3][0, 0, 0]), 30 / 255, places=3)     # each camera's own image
        self.assertEqual(sorted(image.cam_id for image in self.images), [0, 1, 2, 3])
        # each image keeps the camera frame it was uploaded from
        self.assertTrue(all(image.frame is not None and image.frame.cam_id == image.cam_id and image.frame.timestamp == image.timestamp
                            for image in self.images))

    def test_beyond_the_bound_the_oldest_whole_set_is_dropped_counted_and_handed_on_with_its_images_none(self) -> None:
        held, go = threading.Event(), threading.Event()

        def hold(snapshot: ImageSnapshot) -> None:      # the first set holds the thread: what comes now waits
            if snapshot[1][0] == -1.0:
                held.set()
                go.wait(5.0)
        self.uploader.add_snapshot_callback(hold)
        self.uploader.start()
        self.uploader.submit_set(_set(-1.0))
        self.assertTrue(held.wait(5.0))
        for t in range(WAITING + 2):
            self.uploader.submit_set(_set(float(t)))
        go.set()
        self.wait_for(WAITING + 3)
        times = [snapshot[1][0] for snapshot, _ in self.snapshots]
        self.assertEqual(times, [-1.0] + [float(t) for t in range(WAITING + 2)])                    # in their place
        self.assertEqual([all(image is None for image in snapshot[0].values()) for snapshot, _ in self.snapshots],
                         [False, True, True] + [False] * WAITING)                                    # the dropped two
        self.assertEqual(self.uploader.settings.dropped, 2)
        self.assertTrue(all(len(snapshot[0]) == 4 for snapshot, _ in self.snapshots))      # never a set cut short


    def test_a_failed_upload_goes_on_once_with_its_images_none(self) -> None:
        def fail(*_args) -> None:
            raise ValueError("fails")
        self.uploader._image_upload.upload = fail       # pyright: ignore[reportAttributeAccessIssue]
        self.uploader.start()
        with self.assertLogs('modules.utils.stage', 'ERROR'):
            self.uploader.submit_set(_set(1.0, cams=2))
            self.assertTrue(self.uploader._stage.settle())
        self.assertEqual([snapshot for snapshot, _ in self.snapshots], [({0: None, 1: None}, {0: 1.0, 1: 1.001}, None)])
        self.assertEqual(self.uploader.settings.dropped, 1)

    def test_a_failed_wait_for_the_stream_sends_the_set_no_second_time(self) -> None:
        finished: list[GpuImage] = []
        self.uploader.add_finished_gpu_image_callback(finished.append)
        self.uploader._stream = FailingStream()
        self.uploader.start()
        with self.assertLogs('modules.inference.preprocessing.batch_uploader', 'ERROR'):
            self.uploader.submit_set(_set(1.0, cams=2))
            self.assertTrue(self.uploader._stage.settle())
        self.assertEqual((len(self.snapshots), len(self.images), finished), (1, 2, []))
        self.assertEqual(self.uploader.settings.dropped, 0)

    def test_tracklets_are_straightened_as_their_frames_in_the_set(self) -> None:
        handed: list[CameraTracklets] = []
        self.uploader.add_tracklet_callback(handed.append)
        self.uploader.start()
        frames = _set(1.0, cams=2)
        frames[1] = CameraFrame(1, FrameType.VIDEO, frames[1].image, frames[1].timestamp, mirror=True, straightened=False)
        self.uploader.submit_set(frames)
        self.assertTrue(self.uploader._stage.settle())
        box = Rect(0.1, 0.2, 0.3, 0.4)
        for cam_id, frame in frames.items():
            tracklet = CameraTracklet(cam_id=cam_id, id=1, status=TrackingStatus.TRACKED, roi=box, age=1,
                                      timestamp=frame.timestamp)
            self.uploader.submit_tracklets(CameraTracklets(cam_id, frame.timestamp, [tracklet], straightened=False))
        wait_for(lambda: len(handed) >= 2, 5.0)
        by_camera = {message.cam_id: message for message in handed}
        self.assertEqual(by_camera[0].tracklets[0].roi, box)                    # straight on the device: as it came
        self.assertAlmostEqual(by_camera[1].tracklets[0].roi.x, 0.6)            # mirrored as its frame
        self.assertTrue(all(message.straightened for message in handed))

    def test_tracklets_before_their_camera_s_first_frame_go_on_empty_and_are_counted_unless_they_are_straight(self) -> None:
        handed: list[CameraTracklets] = []
        self.uploader.add_tracklet_callback(handed.append)
        self.uploader.start()
        tracklet = CameraTracklet(cam_id=0, id=1, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=1, timestamp=1.0)
        for straight in (False, True):
            self.uploader.submit_tracklets(CameraTracklets(0, 1.0, [tracklet], straightened=straight))
        self.assertTrue(self.uploader._stage.settle())
        self.assertEqual([(message.tracklets, message.straightened) for message in handed], [([], True), ([tracklet], True)])
        self.assertEqual(self.uploader.settings.dropped, 1)
        self.assertEqual(self.uploader._early_warning.total, 1)


if __name__ == '__main__':
    unittest.main()
