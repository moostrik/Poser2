"""TrtEngine on an engine built from the stub model, batch range 1 to 2: a `max_batch` outside the range is refused at
load, and a batch outside it at run, each naming the engine file. Skipped where TensorRT cannot be imported."""

import os
import tempfile
import unittest

import torch

from .test_onnx_engine import write_stub_model

try:
    import tensorrt as trt
    from ..trt_engine import TrtEngine
except ImportError:
    trt = None


def build_stub_engine(onnx_file: str, engine_file: str) -> None:
    """The stub model as a TensorRT engine for a batch of 1 to 2."""
    assert trt is not None
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_file):
        raise RuntimeError(f"cannot parse {onnx_file}: {parser.get_error(0)}")
    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    profile.set_shape('x', (1, 3), (2, 3), (2, 3))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("cannot build the stub engine")
    with open(engine_file, 'wb') as f:
        f.write(serialized)


@unittest.skipIf(trt is None, "TensorRT cannot be imported")
class BatchRangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        onnx_file: str = os.path.join(cls.folder.name, 'stub.onnx')
        cls.engine_file = os.path.join(cls.folder.name, 'stub.trt')
        write_stub_model(onnx_file)
        build_stub_engine(onnx_file, cls.engine_file)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def load(self, max_batch: int | None) -> 'TrtEngine':
        engine = TrtEngine(self.engine_file, max_batch)
        engine.setup(torch.cuda.Stream())
        return engine

    def test_a_max_batch_inside_the_range_loads(self) -> None:
        engine = self.load(2)
        self.assertEqual(engine.batch_range, (1, 2))

    def test_without_max_batch_nothing_is_checked(self) -> None:
        self.assertEqual(self.load(None).batch_range, (1, 2))

    def test_a_max_batch_outside_the_range_is_refused_with_the_file(self) -> None:
        with self.assertRaises(RuntimeError) as raised:
            self.load(3)
        self.assertIn(self.engine_file, str(raised.exception))
        self.assertIn("1 to 2", str(raised.exception))

    def test_a_run_outside_the_range_raises_with_the_file(self) -> None:
        engine = self.load(2)
        with self.assertRaises(RuntimeError) as raised:
            engine.run({'x': torch.ones((3, 3), device='cuda')})
        self.assertIn(self.engine_file, str(raised.exception))

    def test_a_run_inside_the_range_runs(self) -> None:
        engine = self.load(2)
        outputs = engine.run({'x': torch.ones((2, 3), device='cuda')})
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(outputs['doubled'].cpu(), torch.full((2, 3), 2.0)))


if __name__ == '__main__':
    unittest.main()
