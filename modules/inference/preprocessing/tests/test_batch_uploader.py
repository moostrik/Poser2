"""The batch uploader: a set in, its images and the set out on its own thread, the oldest whole set dropped beyond
its bound. Runs on a CUDA install."""

import threading
import unittest

import numpy as np
import torch

from modules.camera import CameraFrame, FrameType
from modules.inference.tests.wait import wait_for

from .. import BatchUploader, GpuImage, ImageSnapshot, MissingUpload
from ..batch_uploader import WAITING


def _set(timestamp: float, cams: int = 4) -> dict[int, CameraFrame]:
    """A moment of `cams` mono cameras, each frame stamped `timestamp` plus its camera's offset."""
    return {cam_id: CameraFrame(cam_id, FrameType.VIDEO, np.full((48, 64), cam_id * 10, np.uint8), timestamp + cam_id * 0.001)
            for cam_id in range(cams)}


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class BatchUploaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.uploader = BatchUploader()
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

    def test_beyond_the_bound_the_oldest_whole_set_is_dropped_counted_and_handed_on_as_missing(self) -> None:
        held, go = threading.Event(), threading.Event()

        def hold(snapshot: ImageSnapshot) -> None:      # the first set holds the thread: what comes now waits
            if snapshot[1][0] == -1.0:
                held.set()
                go.wait(5.0)
        self.uploader.add_snapshot_callback(hold)
        missing: list[MissingUpload] = []
        self.uploader.add_missing_callback(missing.append)
        self.uploader.start()
        self.uploader.submit_set(_set(-1.0))
        self.assertTrue(held.wait(5.0))
        for t in range(WAITING + 2):
            self.uploader.submit_set(_set(float(t)))
        go.set()
        self.wait_for(WAITING + 1)
        times = [snapshot[1][0] for snapshot, _ in self.snapshots]
        self.assertEqual(times, [-1.0] + [float(t) for t in range(2, WAITING + 2)])
        self.assertEqual(self.uploader.dropped, 2)
        self.assertTrue(all(len(snapshot[0]) == 4 for snapshot, _ in self.snapshots))      # never a set cut short
        self.assertEqual([(m.kind, sorted(m.timestamps)) for m in missing], [(FrameType.VIDEO, [0, 1, 2, 3])] * 2)
        self.assertEqual([m.timestamps[0] for m in missing], [0.0, 1.0])


if __name__ == '__main__':
    unittest.main()
