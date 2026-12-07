"""The runner's start on a stub model: `wait_ready` returns once the setup is done, and raises a failed setup's error,
logged once by the stage."""

import unittest

import torch

from ..runner import Runner
from ..settings import RunnerSettings


class StubModel:
    """A model whose setup does nothing, or raises `error`."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error: Exception | None = error

    def setup(self, stream: torch.cuda.Stream) -> None:
        if self.error is not None:
            raise self.error

    def process(self, items: dict[int, object]) -> None:
        pass

    def drop(self, key: int, item: object) -> None:
        pass


class WaitReadyTest(unittest.TestCase):
    def test_a_model_that_sets_up_is_ready(self) -> None:
        runner: Runner[object] = Runner(StubModel(), RunnerSettings(), "stub")
        runner.start()
        try:
            runner.wait_ready()
            self.assertTrue(runner.is_ready)
        finally:
            runner.stop()

    def test_a_failing_setup_raises_its_error_from_wait_ready(self) -> None:
        runner: Runner[object] = Runner(StubModel(FileNotFoundError("stub.onnx")), RunnerSettings(), "stub")
        with self.assertLogs('modules.utils.stage', level='ERROR') as logs:
            runner.start()
            try:
                with self.assertRaises(RuntimeError) as raised:
                    runner.wait_ready()
            finally:
                runner.stop()
        self.assertIn("stub.onnx", str(raised.exception))
        self.assertFalse(runner.is_ready)
        self.assertEqual(len(logs.output), 1)


if __name__ == '__main__':
    unittest.main()
