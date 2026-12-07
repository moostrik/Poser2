"""The detector thread end to end on a stub model: a graph with the YOLOv8 or the YOLO26 output shape
that reports the same person in every image, so the batching on the GPU, the decoding and the callbacks
are checked without the real model (ONNX Runtime's CUDA provider)."""

import os
import tempfile
import unittest

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from modules.perception import GpuImage, Runtime, ScheduledRunnerSettings
from modules.perception import BoxLayout, PersonDetectorModel
from modules.perception.person import PersonDetector, PersonDetectorSettings
from modules.perception.tests.wait import wait_for
from modules.tracker import OcSortTracker
from modules.utils import Rect

WIDTH, HEIGHT = 512, 448
MODEL_FILE = 'yolov8n_coco_512x448.onnx'


def write_stub_model(path: str, symbolic: bool = False, corners: bool = False, width: int = WIDTH, height: int = HEIGHT) -> None:
    """input (N, 3, height, width) -> output (N, 84, 2): candidate 0 a person at the middle with score
    0.9, a quarter of the width and half the height, candidate 1 a person with score 0.2; its box as YOLOv8's center and size or, with
    `corners`, as YOLO26's corners. `symbolic` gives the input the shape ultralytics exports, (N, 3, height, width)."""
    rows = np.zeros((1, 84, 2), dtype=np.float32)
    box = (width * 3 / 8, height / 4, width * 5 / 8, height * 3 / 4) if corners else (width / 2, height / 2, width / 4, height / 2)
    rows[0, 0:5, 0] = (*box, 0.9)
    rows[0, 0:5, 1] = (100, 100, 150, 150, 0.2) if corners else (100, 100, 50, 50, 0.2)
    nodes = [
        helper.make_node('Shape', ['images'], ['shape']),
        helper.make_node('Gather', ['shape', 'zero'], ['batch'], axis=0),
        helper.make_node('Concat', ['batch', 'tail'], ['out_shape'], axis=0),
        helper.make_node('Expand', ['rows', 'out_shape'], ['output0']),
    ]
    graph = helper.make_graph(
        nodes, 'stub_yolo',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['N', 3, 'height', 'width'] if symbolic else ['N', 3, height, width])],
        [helper.make_tensor_value_info('output0', TensorProto.FLOAT, ['N', 84, 2])],
        initializer=[
            numpy_helper.from_array(rows, 'rows'),
            numpy_helper.from_array(np.array([0], dtype=np.int64), 'zero'),
            numpy_helper.from_array(np.array([84, 2], dtype=np.int64), 'tail'),
        ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, path)


def uploaded(cam_id: int, height: int, width: int, timestamp: float) -> GpuImage:
    """An image as an uploader hands it on: float16 RGB CHW on the GPU, with its written event."""
    image: torch.Tensor = torch.zeros((3, height, width), dtype=torch.float16, device='cuda')
    ready = torch.cuda.Event()
    ready.record()
    return GpuImage(cam_id, timestamp, image, ready)


def onnx_settings(folder: str) -> PersonDetectorSettings:
    """The detector's settings, its runner on ONNX Runtime with its models in `folder`."""
    settings = PersonDetectorSettings()
    settings.runner.runtime = Runtime.ONNX
    settings.runner.onnx_path = folder
    settings.initialize()
    return settings


class PersonDetectorTest(unittest.TestCase):
    symbolic: bool = False
    model: PersonDetectorModel = PersonDetectorModel.YOLOV8N

    def setUp(self) -> None:
        self.folder = tempfile.mkdtemp()
        card = self.model.card
        write_stub_model(os.path.join(self.folder, f'{card.name}.onnx'), self.symbolic,
                         card.layout == BoxLayout.CORNERS, card.width, card.height)
        self.settings = onnx_settings(self.folder)
        self.detector = PersonDetector(self.model, self.settings, 3)     # cameras 0 to 2
        self.detections = []
        self.detector.add_detection_callback(self.detections.append)
        self.detector.start()
        self.assertTrue(wait_for(lambda: self.detector.is_ready))

    def tearDown(self) -> None:
        self.detector.stop()

    def test_every_submitted_image_gets_its_detection_with_boxes_normalized_to_the_frame_and_its_time(self) -> None:
        self.detector.submit(uploaded(0, 600, 800, 1.5))       # another size
        self.detector.submit(uploaded(2, 300, 400, 2.5))
        self.assertTrue(wait_for(lambda: len(self.detections) == 2))
        by_cam = {d.cam_id: d for d in self.detections}
        self.assertEqual(set(by_cam), {0, 2})
        self.assertEqual((by_cam[0].timestamp, by_cam[2].timestamp), (1.5, 2.5))
        for d in by_cam.values():
            self.assertEqual(len(d.boxes), 1)                                   # the 0.2 one is under the threshold
            self.assertEqual(d.boxes[0], Rect(0.375, 0.25, 0.25, 0.5))
            self.assertAlmostEqual(d.scores[0], 0.9, places=5)

    def test_the_batch_is_the_images_at_the_model_s_size_lying_in_memory_as_its_shape_says(self) -> None:
        """The engines take the buffer's address, so a tensor that is only a view of another order
        reaches the model scrambled."""
        batch = self.detector._batch([uploaded(0, 600, 800, 0.0), uploaded(1, 720, 896, 0.0)])
        torch.cuda.synchronize()
        self.assertEqual(tuple(batch.shape), (2, 3, self.model.card.height, self.model.card.width))
        self.assertEqual(batch.dtype, torch.float32)
        self.assertTrue(batch.is_contiguous())

    def test_the_image_is_stretched_whole_into_the_model(self) -> None:
        image = uploaded(0, 600, 800, 0.0)
        image.image[0, :, :400] = 1.0                           # red on the left half
        batch = self.detector._batch([image])
        torch.cuda.synchronize()
        red = batch[0, 0].cpu().numpy()
        half: int = self.model.card.width // 2
        self.assertTrue(np.allclose(red[:, :half - 1], 1.0) and np.allclose(red[:, half + 1:], 0.0))

    def test_a_dropped_image_goes_on_as_an_empty_detection(self) -> None:
        self.detector.drop(0, uploaded(0, 448, 512, 1.0))      # as its stage hands on a dropped one
        self.assertEqual([(d.cam_id, d.timestamp, d.boxes) for d in self.detections], [(0, 1.0, [])])

    def test_a_failed_run_is_counted_and_ticks_the_tracker_with_no_boxes(self) -> None:
        tracker = OcSortTracker(0)
        heard: list[tuple[float, int]] = []
        tracker.add_tracklet_callback(lambda message: heard.append((message.timestamp, len(message.tracklets))))
        self.detector.add_detection_callback(tracker.submit_detection)
        infer = self.detector._infer

        def fail(batch: torch.Tensor) -> tuple[np.ndarray, None]:
            raise ValueError("fails")
        self.detector._infer = fail
        with self.assertLogs('modules.utils.stage', 'ERROR'):
            self.detector.submit(uploaded(0, 448, 512, 1.0))
            self.assertTrue(wait_for(lambda: len(heard) == 1))
        self.detector._infer = infer
        self.assertEqual((heard, len(self.detections), self.detector.runner.dropped), ([(1.0, 0)], 1, 1))

    def test_the_threshold_is_read_at_use(self) -> None:
        self.settings.confidence = 0.1
        self.detector.submit(uploaded(0, 448, 512, 0.0))
        self.assertTrue(wait_for(lambda: len(self.detections) == 1))
        self.assertEqual(len(self.detections[0].boxes), 2)


class SymbolicInputTest(PersonDetectorTest):
    """The shape ultralytics exports: height and width as symbols."""
    symbolic = True


class Yolo26Test(PersonDetectorTest):
    """YOLO26n at an OAK4 size, its boxes as corners."""
    model = PersonDetectorModel.YOLO26N


class ModelFileTest(unittest.TestCase):
    def test_the_card_and_the_runtime_pick_the_file_each_in_its_own_folder(self) -> None:
        settings = ScheduledRunnerSettings(runtime=Runtime.ONNX, onnx_path='onnx_folder', engine_path='engine_folder')
        card = PersonDetectorModel.YOLO26N.card
        self.assertEqual((card.width, card.height), (640, 512))
        self.assertEqual(settings.model_file(card.name), 'onnx_folder/yolo26n_coco_640x512_fp16.onnx')
        settings.runtime = Runtime.TRT
        self.assertEqual(settings.model_file(card.name), 'engine_folder/yolo26n_coco_640x512_fp16.trt')

    def test_yolov8n_is_the_oak_d_s_with_centers_and_yolo26n_and_its_seg_the_oak4_s_with_corners(self) -> None:
        self.assertEqual([(m.card.name, m.card.layout, m.card.masks) for m in PersonDetectorModel],
                         [('yolov8n_coco_512x448', BoxLayout.CENTER, False), ('yolo26n_coco_640x512_fp16', BoxLayout.CORNERS, False),
                          ('yolo26n_seg_coco_640x512_fp16', BoxLayout.CORNERS, True)])


class MissingModelTest(unittest.TestCase):
    def test_a_missing_file_fails_to_load_with_its_name(self) -> None:
        detector = PersonDetector(PersonDetectorModel.YOLOV8N, onnx_settings(tempfile.mkdtemp()), 1)
        try:
            with self.assertLogs('modules.utils.stage', level='ERROR') as logs:
                detector.start()
                with self.assertRaises(RuntimeError) as raised:
                    detector.wait_ready()
        finally:
            detector.stop()
        self.assertFalse(detector.is_ready)
        self.assertIn(MODEL_FILE, logs.output[0])
        self.assertIn(MODEL_FILE, str(raised.exception))


if __name__ == '__main__':
    unittest.main()
