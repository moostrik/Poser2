from enum import IntEnum, auto


class Runtime(IntEnum):
    """What runs a model on the PC: ONNX Runtime or TensorRT."""
    ONNX = auto()
    TRT =  auto()
