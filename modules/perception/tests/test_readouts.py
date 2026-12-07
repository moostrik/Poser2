"""Each producer's readout: its stream counted where it ran, never where an item was dropped, and judged on the app's
tick against the cameras' rate over its interval; the masks gray while off, the faces judged against the images
handed to them and gray without. The models are built, not loaded; the person detector's run uses its stub model
(ONNX Runtime's CUDA provider)."""

import math
import os
import tempfile
import time
import unittest
from typing import cast

import torch

from modules.camera import StreamMeter
from modules.perception import (Depth, FaceDetectorModel, GpuImage, PerceptionFrameJoin, PerceptionFrameJoinSettings,
                                PersonDetectorModel, PersonSegmenterModel, PoseDetectorModel)
from modules.perception.face import FaceDetector, FaceDetectorSettings
from modules.perception.person import PersonDetector, PersonDetectorSettings
from modules.perception.person.tests.test_person_detector import MODEL_FILE, onnx_settings, uploaded, write_stub_model
from modules.perception.pose import PoseDetector, PoseDetectorSettings
from modules.perception.segmentation import PersonSegmenter, PersonSegmenterSettings
from modules.utils import FPS, Verdict

from .wait import wait_for

RATE: float = 30.0          # the cameras' rate (/s)
SECONDS: float = 2.0        # how long a stream is fed


def feed(meter: StreamMeter | FPS, fps: float) -> None:
    """Items at `fps` from 0 to `SECONDS`, each captured 10 ms before it is made."""
    for i in range(round(fps * SECONDS) + 1):
        if isinstance(meter, FPS):
            meter.processed(i / fps)
        else:
            meter.add(i / fps, i / fps - 0.010)


def image(cam_id: int = 0) -> GpuImage:
    """An uploaded image as a dropped one is handed over: never read."""
    return GpuImage(cam_id, 1.0, torch.zeros((3, 4, 4)), cast(torch.cuda.Event, None))


class PoseReadoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = PoseDetectorSettings()
        self.settings.initialize()
        self.model = PoseDetector(PoseDetectorModel.RTMPOSE_L, self.settings, 1, 1, RATE)

    def test_the_poses_are_judged_against_the_cameras_rate_over_the_interval(self) -> None:
        feed(self.model._meters[0], RATE / 2)
        self.settings.runner.interval = 2
        self.model.update(SECONDS)
        self.assertEqual(self.settings.poses.health, Verdict.GREEN)
        self.settings.runner.interval = 1
        self.model.update(SECONDS)
        self.assertEqual(self.settings.poses.health, Verdict.AMBER)

    def test_a_set_without_players_counts_and_one_off_its_turn_or_dropped_does_not(self) -> None:
        self.model.process({0: (None, {0: 1.0}, [], [], None)})
        self.model.drop(0, ({}, {0: 1.0}, [], [], None))
        self.model.update(time.perf_counter())
        self.assertTrue(math.isnan(self.settings.poses.latency))
        self.model.process({0: ({}, {0: 1.0}, [], [], None)})
        self.model.update(time.perf_counter())
        self.assertFalse(math.isnan(self.settings.poses.latency))

    def test_without_the_cameras_rate_it_is_gray(self) -> None:
        model = PoseDetector(PoseDetectorModel.RTMPOSE_L, self.settings, 1, 1)
        feed(model._meters[0], RATE)
        model.update(SECONDS)
        self.assertEqual(self.settings.poses.health, Verdict.GREY)


class MaskReadoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = PersonSegmenterSettings()
        self.settings.initialize()
        self.model = PersonSegmenter(PersonSegmenterModel.RVM, self.settings, 1, (6, 8), 1, RATE)

    def test_the_masks_are_judged_against_the_cameras_rate_over_the_interval(self) -> None:
        feed(self.model._meters[0], RATE / 2)
        self.settings.runner.interval = 2
        self.model.update(SECONDS)
        self.assertEqual(self.settings.masks.health, Verdict.GREEN)
        self.settings.runner.interval = 1
        self.model.update(SECONDS)
        self.assertEqual(self.settings.masks.health, Verdict.AMBER)

    def test_the_masks_are_gray_while_off(self) -> None:
        feed(self.model._meters[0], RATE)
        self.settings.enabled = False
        self.model.update(SECONDS)
        self.assertEqual(self.settings.masks.health, Verdict.GREY)

    def test_a_set_without_players_counts_and_one_off_its_turn_or_dropped_does_not(self) -> None:
        self.model.process({0: (None, {0: 1.0}, [], [], [], [], None)})
        self.model.drop(0, ({}, {0: 1.0}, [], [], [], [], None))
        self.model.update(time.perf_counter())
        self.assertTrue(math.isnan(self.settings.masks.latency))
        self.model.process({0: ({}, {0: 1.0}, [], [], [], [], None)})
        self.model.update(time.perf_counter())
        self.assertFalse(math.isnan(self.settings.masks.latency))


class DetectionReadoutTest(unittest.TestCase):
    def test_the_detections_are_judged_against_the_cameras_rate_over_the_interval(self) -> None:
        settings = PersonDetectorSettings()
        settings.initialize()
        model = PersonDetector(PersonDetectorModel.YOLO26N, settings, 1, RATE)
        feed(model._meters[0], RATE / 2)
        settings.runner.interval = 2
        model.update(SECONDS)
        self.assertEqual(settings.detections.health, Verdict.GREEN)
        settings.runner.interval = 1
        model.update(SECONDS)
        self.assertEqual(settings.detections.health, Verdict.AMBER)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_a_run_counts_and_a_dropped_image_does_not(self) -> None:
        folder: str = tempfile.mkdtemp()
        write_stub_model(os.path.join(folder, MODEL_FILE))
        settings: PersonDetectorSettings = onnx_settings(folder)
        model = PersonDetector(PersonDetectorModel.YOLOV8N, settings, 1, RATE)
        detections: list = []
        model.add_detection_callback(detections.append)
        model.drop(0, image())
        model.update(time.perf_counter())
        self.assertTrue(math.isnan(settings.detections.latency))
        model.start()
        try:
            self.assertTrue(wait_for(lambda: model.is_ready))
            model.submit(uploaded(0, 300, 400, time.perf_counter()))
            self.assertTrue(wait_for(lambda: len(detections) == 2))
        finally:
            model.stop()
        model.update(time.perf_counter())
        self.assertFalse(math.isnan(settings.detections.latency))


class FaceReadoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = FaceDetectorSettings()
        self.settings.initialize()
        self.model = FaceDetector(FaceDetectorModel.SCRFD_10G, self.settings, 1, 1)

    def test_the_faces_are_judged_against_the_images_handed_to_them(self) -> None:
        feed(self.model._images[0], RATE)
        feed(self.model._meters[0], RATE)
        self.model.update(SECONDS)
        self.assertEqual(self.settings.faces.health, Verdict.GREEN)

    def test_faces_slower_than_their_images_are_off(self) -> None:
        feed(self.model._images[0], RATE)
        feed(self.model._meters[0], RATE / 2)
        self.model.update(SECONDS)
        self.assertEqual(self.settings.faces.health, Verdict.AMBER)

    def test_the_faces_are_gray_without_images(self) -> None:
        feed(self.model._meters[0], RATE)
        self.model.update(SECONDS)
        self.assertEqual(self.settings.faces.health, Verdict.GREY)

    def test_a_dropped_image_does_not_count(self) -> None:
        self.model.drop(0, image())
        self.model.update(time.perf_counter())
        self.assertTrue(math.isnan(self.settings.faces.latency))


class PerceptionFrameReadoutTest(unittest.TestCase):
    def test_the_perception_frames_are_judged_against_the_cameras_rate(self) -> None:
        settings = PerceptionFrameJoinSettings()
        settings.initialize()
        join = PerceptionFrameJoin(settings, (Depth,), 1, RATE)
        feed(join._meters[0], RATE)
        join.update(SECONDS)
        self.assertEqual(settings.health, Verdict.GREEN)
        join = PerceptionFrameJoin(settings, (Depth,), 1, RATE)
        feed(join._meters[0], RATE / 2)
        join.update(SECONDS)
        self.assertEqual(settings.health, Verdict.AMBER)


if __name__ == '__main__':
    unittest.main()
