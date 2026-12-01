"""The pose estimator's queue on its own thread, with a fake model: a batch replaced while the model runs is counted,
not run; the batches it ran reach the callbacks from its thread, normalized to the model's input."""

import threading
import unittest

import numpy as np
import torch

from modules.perception import ModelType, crop, pose
from modules.pose import BBox, Frame, Points2D, PoseModel, NUM_KEYPOINTS
from modules.utils import Rect


class FakeModel:
    """The estimator's model steps without a GPU: its `_infer`, blocking until released."""
    model_width = 288
    model_height = 384

    def __init__(self) -> None:
        self.running = threading.Event()
        self.release = threading.Event()

    def infer(self, images: list[torch.Tensor], ready: torch.cuda.Event | None) -> tuple[np.ndarray, np.ndarray]:
        self.running.set()
        self.release.wait(2.0)
        n = len(images)
        simcc_x = np.zeros((n, NUM_KEYPOINTS, self.model_width * 2), np.float32)
        simcc_y = np.zeros((n, NUM_KEYPOINTS, self.model_height * 2), np.float32)
        simcc_x[:, :, 144] = 0.9        # x 72 of 288
        simcc_y[:, :, 384] = 0.8        # y 192 of 384
        return simcc_x, simcc_y


def crop_image() -> crop.Image:
    return crop.Image(crop=torch.zeros(1))


class PoseEstimatorTest(unittest.TestCase):
    def test_a_batch_replaced_while_the_model_runs_is_counted_and_goes_on_with_nan_points(self) -> None:
        settings = pose.PoseEstimatorSettings(model_type=ModelType.ONNX)
        settings.initialize()
        estimator = pose.PoseEstimator(settings)
        runner = FakeModel()
        estimator._setup = lambda: None
        estimator._infer = runner.infer
        told: list[tuple[list[int], str]] = []
        points: list[np.ndarray] = []
        done = threading.Event()

        captures: list[dict[int, float]] = []

        def on_frames(frames, timestamps) -> None:
            captures.append(timestamps)
            told.append((sorted(frames), threading.current_thread().name))
            points.extend(frame[Points2D].values[0] for frame in frames.values())
            if len(told) == 3:
                done.set()

        estimator.add_pose_set_callback(on_frames)
        estimator.start()
        try:
            for _ in range(200):
                if estimator.is_ready:
                    break
                threading.Event().wait(0.01)
            frame = Frame(track_id=0, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.0, 0.0, 1.0, 1.0))})
            estimator.submit({0: frame}, {0: crop_image()}, {0: 1.0})           # runs
            self.assertTrue(runner.running.wait(2.0))
            estimator.submit({1: frame}, {1: crop_image()}, {0: 1.1})           # waits
            estimator.submit({2: frame}, {2: crop_image()}, {0: 1.2})           # replaces it
            runner.release.set()
            self.assertTrue(done.wait(2.0))
        finally:
            estimator.stop()

        self.assertEqual(estimator._stage.dropped, 1)
        self.assertEqual([ids for ids, _ in told], [[0], [1], [2]])     # the replaced one in its place
        self.assertEqual(captures, [{0: 1.0}, {0: 1.1}, {0: 1.2}])      # each with its own set's captures
        self.assertTrue(all(name == 'PoseEstimator' for _, name in told))
        self.assertTrue(np.allclose(points[0], [0.25, 0.5]))   # 72 of 288, 192 of 384
        self.assertTrue(np.all(np.isnan(points[1])))           # the dropped pose's points

    def test_a_failed_run_is_counted_and_goes_on_once_with_nan_points(self) -> None:
        settings = pose.PoseEstimatorSettings(model_type=ModelType.ONNX)
        settings.initialize()
        estimator = pose.PoseEstimator(settings)

        def fail(images, ready) -> tuple[np.ndarray, np.ndarray]:
            raise ValueError("fails")
        estimator._setup = lambda: None
        estimator._infer = fail
        told: list = []
        estimator.add_pose_set_callback(lambda frames, timestamps: told.append((frames, timestamps)))
        estimator.start()
        try:
            with self.assertLogs('modules.utils.stage', 'ERROR'):
                frame = Frame(track_id=0, cam_id=0, timestamp=1.0)
                estimator.submit({0: frame}, {0: crop_image()}, {0: 1.0})
                self.assertTrue(estimator._stage.settle())
        finally:
            estimator.stop()
        self.assertEqual((len(told), told[0][1], estimator._stage.dropped), (1, {0: 1.0}, 1))
        self.assertTrue(np.all(np.isnan(told[0][0][0][Points2D].values)))

    def test_a_player_past_the_largest_batch_is_counted_and_goes_on_without_points(self) -> None:
        settings = pose.PoseEstimatorSettings(model_type=ModelType.ONNX, max_players=2)
        settings.initialize()
        estimator = pose.PoseEstimator(settings)
        runner = FakeModel()
        runner.release.set()
        estimator._setup = lambda: None
        estimator._infer = runner.infer
        told: list = []
        done = threading.Event()

        def on_frames(frames, _timestamps) -> None:
            told.append(frames)
            done.set()

        estimator.add_pose_set_callback(on_frames)
        estimator.start()
        try:
            for _ in range(200):
                if estimator.is_ready:
                    break
                threading.Event().wait(0.01)
            box = {BBox: BBox.from_rect(Rect(0.0, 0.0, 1.0, 1.0))}
            players = {i: Frame(track_id=i, cam_id=0, timestamp=1.5, features=box) for i in range(3)}
            estimator.submit(players, {i: crop_image() for i in range(3)}, {0: 1.5})
            self.assertTrue(done.wait(2.0))
        finally:
            estimator.stop()

        self.assertEqual(estimator._cut_warning.total, 1)
        self.assertEqual(sorted(told[0]), [0, 1, 2])
        self.assertEqual(told[0][2].timestamp, 1.5)                              # at its capture time
        self.assertEqual([bool(np.all(np.isnan(told[0][i][Points2D].values))) for i in range(3)], [False, False, True])


    def test_with_the_model_off_every_player_goes_on_without_points(self) -> None:
        settings = pose.PoseEstimatorSettings(model_type=ModelType.ONNX)
        settings.initialize()
        settings.enabled = False
        estimator = pose.PoseEstimator(settings)
        told: list = []
        timestamps: list[dict[int, float]] = []
        estimator.add_pose_set_callback(lambda frames, captured: (told.append(frames), timestamps.append(captured)))
        points = Points2D.from_xy_arrays(np.full(17, 0.5), np.full(17, 0.5), np.full(17, 0.9, np.float32))
        players = {0: Frame(0, 0, 1.0, {Points2D: points}), 1: Frame(1, 0, 1.0)}
        estimator.submit(players, {}, {0: 1.0})
        estimator.submit({}, {}, {0: 1.02})
        self.assertEqual([sorted(frames) for frames in told], [[0, 1], []])
        self.assertEqual(timestamps, [{0: 1.0}, {0: 1.02}])     # the empty set names its image
        self.assertTrue(all(np.isnan(frame[Points2D].values).all() for frame in told[0].values()))


class ModelFileTest(unittest.TestCase):
    def test_each_model_its_size_and_its_name(self) -> None:
        for model, size, name in ((PoseModel.RTMPOSE_L, (288, 384), 'rtmpose-l_384x288_fp16'),
                                  (PoseModel.RTMPOSE_M, (192, 256), 'rtmpose-m_256x192_fp16')):
            settings = pose.PoseEstimatorSettings(pose_model=model)
            self.assertEqual((settings.width, settings.height, settings.model), (*size, name))

    def test_its_file_in_each_folder(self) -> None:
        settings = pose.PoseEstimatorSettings(onnx_path='onnx_folder', engine_path='engine_folder')
        self.assertEqual(settings.model_file(settings.model), 'engine_folder/rtmpose-l_384x288_fp16.trt')
        settings.model_type = ModelType.ONNX
        self.assertEqual(settings.model_file(settings.model), 'onnx_folder/rtmpose-l_384x288_fp16.onnx')

if __name__ == '__main__':
    unittest.main()
