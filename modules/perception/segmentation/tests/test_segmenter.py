"""The segmenter's queue on its own thread, with a fake model: a batch replaced while the model runs is
counted and reaches no callback; the batches it ran reach the callbacks from its thread; every player's memory is
cleared each `reset_interval` batches."""

import threading
import unittest
from unittest.mock import patch

import torch

from modules.perception import ModelType, crop, segmentation
from modules.pose import BBox, Frame
from modules.utils import Rect


class States(dict):
    """The segmenter's recurrent states, its clears counted."""
    resets: int = 0

    def clear(self) -> None:
        self.resets += 1
        super().clear()


class FakeModel:
    """The segmenter's model steps without a GPU: its `_infer`, blocking until released."""
    def __init__(self) -> None:
        self.running = threading.Event()
        self.release = threading.Event()

    def infer(self, images: list[torch.Tensor], track_ids: list[int],
              ready: torch.cuda.Event | None) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
        self.running.set()
        self.release.wait(2.0)
        n = len(images)
        return torch.zeros((n, 1, 1)), torch.zeros((n, 3, 1, 1)), WRITTEN


WRITTEN = torch.cuda.Event()      # the model's event, recorded after its last step


def crop_image() -> crop.Image:
    return crop.Image(crop=torch.zeros(1))


class SegmenterTest(unittest.TestCase):
    def test_a_batch_replaced_while_the_model_runs_is_counted_and_goes_on_with_its_masks_none(self) -> None:
        settings = segmentation.SegmenterSettings(model_type=ModelType.ONNX, reset_interval=2)
        settings.initialize()
        segmenter = segmentation.Segmenter(settings)
        runner = FakeModel()
        states = States()
        segmenter._setup = lambda: None
        segmenter._infer = runner.infer
        segmenter._states = states
        told: list[tuple[list[int], str]] = []
        done = threading.Event()

        events: list[object] = []
        empty: list[list[bool]] = []

        def on_masks(poses, masks) -> None:
            told.append((sorted(masks), threading.current_thread().name))
            events.extend(image.ready for image in masks.values() if image.mask is not None)
            empty.append([image.mask is None for image in masks.values()])
            if len(told) == 3:
                done.set()

        segmenter.add_segmentation_callback(on_masks)
        segmenter.start()
        try:
            for _ in range(200):
                if segmenter.is_ready:
                    break
                threading.Event().wait(0.01)
            frame = Frame(track_id=0, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.0, 0.0, 1.0, 1.0))})
            segmenter.submit({0: frame}, {0: crop_image()})           # runs
            self.assertTrue(runner.running.wait(2.0))
            segmenter.submit({1: frame}, {1: crop_image()})           # waits
            segmenter.submit({2: frame}, {2: crop_image()})           # replaces it
            runner.release.set()
            self.assertTrue(done.wait(2.0))
        finally:
            segmenter.stop()

        self.assertEqual(segmenter._stage.dropped, 1)
        self.assertEqual([ids for ids, _ in told], [[0], [1], [2]])     # the replaced one in its place
        self.assertEqual(empty, [[False], [True], [False]])                # its player's mask None
        self.assertTrue(all(name == 'Segmenter' for _, name in told))
        self.assertTrue(events and all(event is WRITTEN for event in events))    # every image carries the runner's event
        self.assertEqual(states.resets, 1)                     # at the second batch


    def test_a_failed_run_is_counted_and_goes_on_once_with_its_masks_none(self) -> None:
        settings = segmentation.SegmenterSettings(model_type=ModelType.ONNX)
        settings.initialize()
        segmenter = segmentation.Segmenter(settings)

        def fail(images, track_ids, ready) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
            raise ValueError("fails")
        segmenter._setup = lambda: None
        segmenter._infer = fail
        told: list = []
        segmenter.add_segmentation_callback(lambda poses, masks: told.append(masks))
        segmenter.start()
        try:
            with self.assertLogs('modules.utils.stage', 'ERROR'):
                segmenter.submit({0: Frame(track_id=0, cam_id=0, timestamp=1.0)}, {0: crop_image()})
                self.assertTrue(segmenter._stage.settle())
        finally:
            segmenter.stop()
        self.assertEqual((len(told), told[0][0].mask, segmenter._stage.dropped), (1, None, 1))


class LatencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = segmentation.SegmenterSettings(model_type=ModelType.ONNX)
        self.settings.initialize()
        self.segmenter = segmentation.Segmenter(self.settings)

    def hand_on(self, now: float, *cameras: tuple[int, float], masked: bool = True) -> None:
        """A batch with a player of each camera, captured at its time, handed on at `now`."""
        poses = {i: Frame(i, cam_id, timestamp) for i, (cam_id, timestamp) in enumerate(cameras)}
        mask = torch.zeros(1) if masked else None
        with patch('modules.perception.segmentation.segmenter.time.perf_counter', return_value=now):
            self.segmenter._notify_callbacks(poses, {i: segmentation.Image(mask=mask, foreground=mask) for i in poses})

    def test_it_is_the_average_and_the_99th_percentile_of_the_worst_camera(self) -> None:
        for n in range(100):
            self.hand_on(10.0 + n * 0.01, (0, 9.98 + n * 0.01), (1, 9.96 + n * 0.01 - (0.06 if n == 50 else 0.0)))
        self.segmenter.update(11.0)
        self.assertEqual(self.settings.latency, 41)             # camera 1: 40 ms, once 100
        self.assertGreaterEqual(self.settings.latency_p99, 40)

    def test_a_batch_without_players_or_masks_adds_none(self) -> None:
        self.hand_on(10.0)
        self.hand_on(10.0, (0, 9.0), masked=False)
        self.segmenter.update(10.0)
        self.assertEqual((self.settings.latency, self.settings.latency_p99), (0, 0))


class ModelFileTest(unittest.TestCase):
    def test_the_resolution_and_the_runtime_pick_the_file_each_in_its_own_folder(self) -> None:
        settings = segmentation.SegmenterSettings(resolution=segmentation.Resolution.HIGH, onnx_path='onnx_folder',
                                                  engine_path='engine_folder')
        self.assertEqual((settings.width, settings.height), (288, 384))
        self.assertEqual(settings.model_file(settings.model), 'engine_folder/rvm_mobilenetv3_384x288_fp16.trt')
        settings.model_type = ModelType.ONNX
        self.assertEqual(settings.model_file(settings.model), 'onnx_folder/rvm_mobilenetv3_384x288_fp16.onnx')


if __name__ == '__main__':
    unittest.main()
