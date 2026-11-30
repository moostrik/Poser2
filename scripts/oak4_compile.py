"""The OAK4's pose models, each compiled from its FP32 original for the chip through Luxonis's HubAI.

    .venv/Scripts/python scripts/oak4_compile.py [--size l|m] [--models data/models]

Uploads the original, RTMPose-l 384x288 or RTMPose-m 256x192 (`PoseOriginal`), as a private model, with the ImageNet
normalization in its graph (`with_normalization`), its head's first norm within FP16 (`with_scaled_norm`) and m's SiLUs'
inputs bounded (`with_bounded_silu`), compiles it in FP16 (no calibration images), at batch 1, for the BGR crop's bytes,
and writes its archive, which git LFS keeps: only a compile needs `hubai-sdk` and a Hub API key, in `HUBAI_API_KEY`.
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ['LUXONIS_TELEMETRY_ENABLED'] = 'false'

from modules.camera.oak4 import RTMPOSE_ARCHIVES  # noqa: E402
from modules.pose import PoseModel  # noqa: E402

logger = logging.getLogger(__name__)

KEY: str = 'HUBAI_API_KEY'
MEAN: tuple[float, float, float] = (123.675, 116.28, 103.53)     # ImageNet's, RGB, 0 to 255
STD: tuple[float, float, float] = (58.395, 57.12, 57.375)
NORM_SCALE: float = 16.0        # the first norm's input divided by it: its sum of squares, 64476, lies at FP16's limit
SILU_LOW: float = -10.0         # a SiLU's smallest input
SILU_HIGH: float = 1000.0       # no activation is as large: the Clip with both ends runs faster on the chip than the Max


@dataclass(frozen=True)
class PoseOriginal:
    """A pose model's FP32 original, its name on HubAI, its input's height and width, the archive compiled from it, and
    whether its SiLUs' inputs are bounded: l's scores hold without, and bounded it does not keep up with 3 players at 50 fps."""
    file: str
    name: str
    height: int
    width: int
    archive: str
    bounded: bool

    @property
    def input(self) -> dict[str, object]:
        """The input as the compile takes it: the model takes RGB, the camera gives BGR."""
        return {'name': 'input', 'shape': [1, 3, self.height, self.width], 'layout': 'NCHW',
                'encoding': {'from': 'RGB', 'to': 'BGR'}}


ORIGINALS: dict[str, PoseOriginal] = {
    'l': PoseOriginal('rtmpose-l_384x288.onnx', 'rtmpose-l-384x288', 384, 288, RTMPOSE_ARCHIVES[PoseModel.RTMPOSE_L], False),
    'm': PoseOriginal('rtmpose-m_256x192.onnx', 'rtmpose-m-256x192', 256, 192, RTMPOSE_ARCHIVES[PoseModel.RTMPOSE_M], True),
}


def _channels(values: np.ndarray, name: str) -> onnx.TensorProto:
    return numpy_helper.from_array(values.astype(np.float32).reshape(1, 3, 1, 1), name)


def with_normalization(model: onnx.ModelProto) -> None:
    """Puts the normalization at the graph's input, which then takes an RGB image's bytes: HubAI leaves `mean_values` and
    `scale_values` out of an FP16 compile."""
    graph = model.graph
    name: str = graph.input[0].name
    for node in graph.node:
        node.input[:] = ['normalized' if each == name else each for each in node.input]
    graph.initializer.extend([_channels(np.array(MEAN), 'pixel_mean'), _channels(1.0 / np.array(STD), 'pixel_scale')])
    graph.node.insert(0, helper.make_node('Sub', [name, 'pixel_mean'], ['centered'], 'normalize_mean'))
    graph.node.insert(1, helper.make_node('Mul', ['centered', 'pixel_scale'], ['normalized'], 'normalize_scale'))


def with_scaled_norm(model: onnx.ModelProto) -> None:
    """Divides the first norm's input by `NORM_SCALE` before its square and multiplies the root back."""
    nodes = model.graph.node
    total: int = next(i for i, node in enumerate(nodes) if node.op_type == 'ReduceSum')
    square, root = nodes[total - 1], nodes[total + 1]
    if (square.op_type, root.op_type) != ('Mul', 'Sqrt') or square.input[0] != square.input[1]:
        raise ValueError('the first ReduceSum is not a norm: not the pose model this script knows')
    values, norm = square.input[0], root.output[0]
    square.input[:] = ['norm_input', 'norm_input']
    root.output[0] = 'norm_scaled'
    model.graph.initializer.extend([numpy_helper.from_array(np.array(1.0 / NORM_SCALE, np.float32), 'norm_down'),
                                    numpy_helper.from_array(np.array(NORM_SCALE, np.float32), 'norm_up')])
    nodes.insert(total + 2, helper.make_node('Mul', ['norm_scaled', 'norm_up'], [norm], 'norm_scale_up'))
    nodes.insert(total - 1, helper.make_node('Mul', [values, 'norm_down'], ['norm_input'], 'norm_scale_down'))


def with_bounded_silu(model: onnx.ModelProto) -> None:
    """Bounds each SiLU's input at `SILU_LOW`, where the SiLU is 0 within 0.0005: the chip's FP16 Sigmoid is off by an
    amount that a large negative input would multiply."""
    graph = model.graph
    silus: dict[str, str] = {node.output[0]: node.input[0] for node in graph.node if node.op_type == 'Sigmoid'}
    nodes: list[onnx.NodeProto] = []
    bounded: int = 0
    for node in graph.node:
        if node.op_type == 'Sigmoid':               # put back at its SiLU, after the bound
            continue
        sigmoid: str | None = next((name for name in node.input if name in silus), None)
        if sigmoid is not None:
            if node.op_type != 'Mul' or silus[sigmoid] not in node.input:
                raise ValueError(f'{node.name} takes a Sigmoid and is no SiLU: not a pose model this script knows')
            low: str = f'{silus[sigmoid]}_bounded'
            nodes.append(helper.make_node('Clip', [silus[sigmoid], 'silu_low', 'silu_high'], [low], f'{low}_clip'))
            nodes.append(helper.make_node('Sigmoid', [low], [sigmoid], f'{low}_sigmoid'))
            node.input[:] = [low, sigmoid]
            bounded += 1
        nodes.append(node)
    if bounded != len(silus):
        raise ValueError(f'{bounded} SiLUs of {len(silus)} Sigmoids: not a pose model this script knows')
    graph.initializer.extend([numpy_helper.from_array(np.array(value, np.float32), name)
                              for name, value in (('silu_low', SILU_LOW), ('silu_high', SILU_HIGH))])
    del graph.node[:]
    graph.node.extend(nodes)


def prepared(models: Path, original: PoseOriginal) -> onnx.ModelProto:
    """The original in `models` as it is compiled."""
    model: onnx.ModelProto = onnx.load(models / original.file)
    if original.bounded:
        with_bounded_silu(model)
    with_scaled_norm(model)
    with_normalization(model)
    onnx.checker.check_model(model)
    return model


def compile_pose(models: Path, original: PoseOriginal) -> int:
    """Compiles the original in `models` and writes its archive beside it; 0 when done."""
    from hubai_sdk import HubAIClient

    client = HubAIClient()
    model = next((m for m in client.models.list_models(is_public=False) if m.name == original.name), None)
    if model is None:
        model = client.models.create_model(original.name, is_public=False)
    if model.is_public is not False:
        logger.error(f'the model {original.name} on HubAI is not private: nothing is uploaded')
        return 1
    target: Path = models / original.archive
    start: float = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        source: Path = Path(folder) / original.file
        onnx.save(prepared(models, original), source)
        result = client.convert.RVC4(path=str(source), name=original.name, model_id=model.id, is_public=False,
                                     quantization_mode='FP16_STANDARD', opts={'inputs': [original.input]}, output_dir=folder)
        shutil.copyfile(result.downloaded_path, target)
    logger.info(f'{target} ({target.stat().st_size / 1e6:.1f} MB), compiled in {time.perf_counter() - start:.0f} s')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="compile an OAK4 pose model through HubAI into data/models")
    parser.add_argument('--models', default='data/models', help='the folder, the backend\'s model_path')
    parser.add_argument('--size', choices=ORIGINALS, default='l', help='the model: RTMPose-l or RTMPose-m')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    if KEY not in os.environ:
        logger.error(f'{KEY} is not set')
        return 1
    return compile_pose(Path(args.models), ORIGINALS[args.size])


if __name__ == '__main__':
    sys.exit(main())
