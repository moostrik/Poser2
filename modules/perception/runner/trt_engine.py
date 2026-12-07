"""A model through TensorRT: its engine file deserialized by the runtime the models share, its own execution context run
on the worker's stream (`execute_async_v3`), the outputs made on that stream at the shapes the inputs give. Each model
runs its own context on its own thread and stream, without a lock between them. An engine whose batch range lacks its
model's `max_batch` is refused at load, and a shape outside its range at run, each naming the engine file."""

import logging
from threading import Lock

import numpy as np
import tensorrt as trt
import torch

from .engine import Engine

logger = logging.getLogger(__name__)

# One logger for every runtime: TensorRT warns about a second, and uses the first anyway
_trt_logger: trt.Logger = trt.Logger(trt.Logger.ERROR)

_trt_runtime: trt.Runtime | None = None
_trt_runtime_lock = Lock()


class TrtEngine(Engine):
    def __init__(self, model_file: str, max_batch: int | None = None) -> None:
        super().__init__(model_file, max_batch)
        self.batch_range: tuple[int, int] = (0, 0)     # the smallest and largest batch the engine takes, from `setup`
        self._engine: trt.ICudaEngine
        self._context: trt.IExecutionContext
        self._stream: torch.cuda.Stream

    def setup(self, stream: torch.cuda.Stream) -> None:
        with open(self.model_file, 'rb') as f:
            engine_data = f.read()
        self._engine = get_tensorrt_runtime().deserialize_cuda_engine(engine_data)
        if self._engine is None:
            raise RuntimeError(f"Failed to load engine {self.model_file}")
        for i in range(self._engine.num_io_tensors):
            name: str = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
        self.batch_range = self._read_batch_range(self.input_names[0])
        smallest, largest = self.batch_range
        if self.max_batch is not None and not smallest <= self.max_batch <= largest:
            raise RuntimeError(f"Engine {self.model_file} takes a batch of {smallest} to {largest}; its model sends up "
                               f"to {self.max_batch}: build it for this app's batch")
        self._context = self._engine.create_execution_context()
        self._stream = stream

    def _read_batch_range(self, name: str) -> tuple[int, int]:
        """The batch range of an input: its profile's where its batch is dynamic, its one batch where it is fixed."""
        batch: int = int(self._engine.get_tensor_shape(name)[0])
        if batch != -1:
            return batch, batch
        smallest, _, largest = self._engine.get_tensor_profile_shape(name, 0)
        return int(smallest[0]), int(largest[0])

    def dtype(self, name: str) -> torch.dtype:
        return torch.from_numpy(np.empty(0, dtype=trt.nptype(self._engine.get_tensor_dtype(name)))).dtype

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._engine.get_tensor_shape(name))

    def run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        with torch.cuda.stream(self._stream):
            contiguous: dict[str, torch.Tensor] = {name: tensor.contiguous() for name, tensor in inputs.items()}
            for name, tensor in contiguous.items():
                if not self._context.set_input_shape(name, tuple(tensor.shape)):
                    smallest, largest = self.batch_range
                    raise RuntimeError(f"Engine {self.model_file} refuses {name} of shape {tuple(tensor.shape)}; it "
                                       f"takes a batch of {smallest} to {largest}")
                self._context.set_tensor_address(name, tensor.data_ptr())
            for name in self.output_names:      # made on the stream that writes them
                shape: tuple[int, ...] = tuple(self._context.get_tensor_shape(name))
                outputs[name] = torch.empty(shape, dtype=self.dtype(name), device='cuda')
                self._context.set_tensor_address(name, outputs[name].data_ptr())
            self._context.execute_async_v3(stream_handle=self._stream.cuda_stream)
        return outputs


def get_tensorrt_runtime() -> trt.Runtime:
    """The shared TensorRT runtime, made at the first call."""
    global _trt_runtime
    with _trt_runtime_lock:
        if _trt_runtime is None:
            _trt_runtime = trt.Runtime(_trt_logger)
        return _trt_runtime
