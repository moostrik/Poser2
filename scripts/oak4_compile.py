"""The OAK4's pose models, each compiled from its FP32 original for the chip in Luxonis's modelconverter image.

    .venv/Scripts/python scripts/oak4_compile.py --crops <folder> [--size l|m] [--models data/models] [--docker docker]

Takes the original, RTMPose-l 384x288 or RTMPose-m 256x192 (`PoseOriginal`), with the ImageNet normalization in its graph
(`with_normalization`) and the decode of its SimCC outputs to the points (`with_decode`), and compiles it at batch 1 for
the BGR crop's bytes, in 8-bit weights and 16-bit activations but for `wide_weights` (`weight_encodings`), calibrated on
the crops of `scripts/oak4_crops.py`. It writes the archive, which git LFS keeps: only a compile needs Docker and the image.
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.camera.oak4 import KEYPOINTS_OUTPUT, RTMPOSE_ARCHIVES  # noqa: E402
from modules.pose import NUM_KEYPOINTS, PoseModel  # noqa: E402

logger = logging.getLogger(__name__)

IMAGE: str = 'ghcr.io/luxonis/modelconverter-rvc4:2.41.0-latest'      # SNPE 2.41.0
MODEL_FOLDER: str = '/app/shared_with_container'    # the folders in the container
CROP_FOLDER: str = '/app/crops'
OUTPUT_FOLDER: str = '/app/output'
SIMCC_OUTPUTS: tuple[str, str] = ('simcc_x', 'simcc_y')     # the original's
MEAN: tuple[float, float, float] = (123.675, 116.28, 103.53)     # ImageNet's, RGB, 0 to 255
STD: tuple[float, float, float] = (58.395, 57.12, 57.375)
BIAS_LIMIT: float = 2.0 ** 30       # a bias's largest step count: half of its 32 bits
SMALLEST_RANGE: float = 1e-4        # a weight channel's smallest range, the quantizer's own


@dataclass(frozen=True)
class PoseOriginal:
    """A pose model's FP32 original, its input's height and width, the archive compiled from it, and the convolution whose
    weights take 16 bits: at 8 bits their step, on its input's loudest channel, is as large as its output."""
    file: str
    height: int
    width: int
    archive: str
    wide_weights: str

    @property
    def input(self) -> dict[str, Any]:
        """The input as the compile takes it: the model takes RGB, the camera gives BGR."""
        return {'name': 'input', 'shape': [1, 3, self.height, self.width], 'layout': 'NCHW',
                'encoding': {'from': 'RGB', 'to': 'BGR'}, 'calibration': {'path': CROP_FOLDER}}


ORIGINALS: dict[str, PoseOriginal] = {
    'l': PoseOriginal('rtmpose-l_384x288.onnx', 384, 288, RTMPOSE_ARCHIVES[PoseModel.RTMPOSE_L], 'Conv_71'),
    'm': PoseOriginal('rtmpose-m_256x192.onnx', 256, 192, RTMPOSE_ARCHIVES[PoseModel.RTMPOSE_M],
                      '/backbone/stage2/stage2.1/blocks/blocks.0/conv2/pointwise_conv/conv/Conv'),
}


def _initializers(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {each.name: numpy_helper.to_array(each) for each in model.graph.initializer}


def with_normalization(model: onnx.ModelProto) -> None:
    """Puts the normalization into the graph, which then takes an RGB image's bytes: the mean at its input, the scale in
    the first convolution's weights, where modelconverter would fold it under a name `weight_encodings` does not know."""
    graph = model.graph
    name: str = graph.input[0].name
    first = next(node for node in graph.node if name in node.input)
    if first.op_type != 'Conv' or sum(name in node.input for node in graph.node) != 1:
        raise ValueError('the input goes into more than one convolution: not the pose model this script knows')
    weight = next(each for each in graph.initializer if each.name == first.input[1])
    scaled: np.ndarray = numpy_helper.to_array(weight) / np.array(STD, np.float32).reshape(1, 3, 1, 1)
    weight.CopyFrom(numpy_helper.from_array(scaled.astype(np.float32), weight.name))
    first.input[0] = 'centered'
    graph.initializer.append(numpy_helper.from_array(np.array(MEAN, np.float32).reshape(1, 3, 1, 1), 'pixel_mean'))
    graph.node.insert(0, helper.make_node('Sub', [name, 'pixel_mean'], ['centered'], 'normalize_mean'))


def _encoding(low: float, high: float) -> list[dict[str, Any]]:
    """The 16-bit encoding of an activation between `low` and `high`, with 0 on one of its steps."""
    scale: float = (high - low) / 65535
    offset: int = round(low / scale)
    return [{'bitwidth': 16, 'dtype': 'int', 'is_symmetric': 'False', 'min': offset * scale, 'max': (offset + 65535) * scale,
             'scale': scale, 'offset': offset}]


def with_decode(model: onnx.ModelProto) -> dict[str, list[dict[str, Any]]]:
    """Puts `decode_simcc` behind the SimCC outputs: the model then has the one output `KEYPOINTS_OUTPUT`, each point's x
    and y normalized to the crop and its score. Returns the encodings of what it adds, which the calibration's crops need
    not reach to the ends of: a bin past their farthest, or a point without score."""
    graph = model.graph
    bins: dict[str, int] = {each.name: each.type.tensor_type.shape.dim[2].dim_value for each in graph.output}
    if tuple(bins) != SIMCC_OUTPUTS:
        raise ValueError(f'the outputs are {tuple(bins)}: not the pose model this script knows')
    ranges: dict[str, tuple[float, float]] = {'score': (0.0, 1.0), KEYPOINTS_OUTPUT: (-1.0, 1.0)}

    def constant(name: str, value: np.ndarray) -> str:
        graph.initializer.append(numpy_helper.from_array(value, name))
        return name

    def add(operator: str, inputs: list[str], output: str, **attributes: Any) -> str:
        graph.node.append(helper.make_node(operator, inputs, [output], f'decode_{output}', **attributes))
        return output

    low, high = constant('score_low', np.array(0.0, np.float32)), constant('score_high', np.array(1.0, np.float32))
    for output, axis in zip(SIMCC_OUTPUTS, 'xy'):
        add('ArgMax', [output], f'bin_{axis}', axis=2, keepdims=1)
        add('Cast', [f'bin_{axis}'], f'place_{axis}', to=onnx.TensorProto.FLOAT)
        add('Mul', [f'place_{axis}', constant(f'bin_{axis}_width', np.array(1.0 / bins[output], np.float32))], axis)
        add('ReduceMax', [output], f'maximum_{axis}', axes=[2], keepdims=1)
        add('Clip', [f'maximum_{axis}', low, high], f'score_{axis}')
        ranges |= {f'place_{axis}': (0.0, float(bins[output])), axis: (0.0, 1.0), f'score_{axis}': (0.0, 1.0)}
    add('Min', ['score_x', 'score_y'], 'score')
    add('Greater', ['score', low], 'scored')
    without = constant('without_score', np.array(-1.0, np.float32))
    for axis in 'xy':
        add('Where', ['scored', axis, without], f'point_{axis}')
        ranges[f'point_{axis}'] = (-1.0, 1.0)
    add('Concat', ['point_x', 'point_y', 'score'], KEYPOINTS_OUTPUT, axis=2)
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(KEYPOINTS_OUTPUT, onnx.TensorProto.FLOAT, ['batch', NUM_KEYPOINTS, 3]))
    return {name: _encoding(*limits) for name, limits in ranges.items()}


def input_ranges(model: onnx.ModelProto, crops: list[Path]) -> dict[str, float]:
    """The range of each convolution's input over the crops, 0 in it, as the quantizer takes it."""
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    names: list[str] = list(dict.fromkeys(node.input[0] for node in model.graph.node if node.op_type == 'Conv'))
    del probe.graph.output[:]
    probe.graph.output.extend(onnx.ValueInfoProto(name=name) for name in names)
    session = onnxruntime.InferenceSession(probe.SerializeToString(), providers=['CPUExecutionProvider'])
    low, high = dict.fromkeys(names, 0.0), dict.fromkeys(names, 0.0)
    for path in crops:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'{path} is no image')
        pixels: np.ndarray = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
        for name, values in zip(names, session.run(names, {model.graph.input[0].name: pixels})):
            values = np.asarray(values)
            low[name], high[name] = min(low[name], float(values.min())), max(high[name], float(values.max()))
    return {name: high[name] - low[name] for name in names}


def weight_encodings(model: onnx.ModelProto, wide_weights: str, ranges: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    """The weights' encodings, by channel, of the convolutions the quantizer's own do not fit: `wide_weights` at 16 bits,
    and those with a channel whose bias would not fit its 32 bits. A bias's step is its weights' times the input's, so a
    channel of about 0 that has a bias takes the range its bias needs."""
    values: dict[str, np.ndarray] = _initializers(model)
    encodings: dict[str, list[dict[str, Any]]] = {}
    for node in (node for node in model.graph.node if node.op_type == 'Conv'):
        bits: int = 16 if node.name == wide_weights else 8
        levels: int = 2 ** (bits - 1) - 1
        weight, bias = values[node.input[1]], values[node.input[2]]
        limit: np.ndarray = np.maximum(np.abs(weight).reshape(len(weight), -1).max(1), SMALLEST_RANGE)
        needed: np.ndarray = np.abs(bias) / BIAS_LIMIT / (ranges[node.input[0]] / 65535) * levels
        if bits == 8 and (needed <= limit).all():
            continue
        encodings[node.input[1]] = [
            {'bitwidth': bits, 'dtype': 'int', 'is_symmetric': 'True', 'min': -high, 'max': high, 'scale': high / levels,
             'offset': -levels - 1} for high in np.maximum(limit, needed).astype(float).tolist()]
    if not any(each[0]['bitwidth'] == 16 for each in encodings.values()):
        raise ValueError(f'no convolution {wide_weights}: not the pose model this script knows')
    return encodings


def compile_pose(models: Path, original: PoseOriginal, crops: Path, docker: str) -> int:
    """Compiles the original in `models` and writes its archive beside it; 0 when done."""
    images: list[Path] = sorted(crops.glob('*.png'))
    if not images:
        logger.error(f'no crops in {crops}')
        return 1
    start: float = time.perf_counter()
    model: onnx.ModelProto = onnx.load(models / original.file)
    with_normalization(model)
    activations = with_decode(model)
    onnx.checker.check_model(model)
    encodings = weight_encodings(model, original.wide_weights, input_ranges(model, images))
    target: Path = models / original.archive
    with tempfile.TemporaryDirectory(dir=crops.resolve().parent) as folder:       # on the crops' drive, which Docker mounts
        source, output = Path(folder) / 'model', Path(folder) / 'output'
        source.mkdir()
        output.mkdir()
        onnx.save(model, source / original.file)
        (source / 'encodings.json').write_text(json.dumps(
            {'version': '0.6.1', 'activation_encodings': activations, 'param_encodings': encodings}))
        (source / 'config.yaml').write_text(json.dumps({    # JSON is YAML
            'name': Path(original.file).stem, 'input_model': f'{MODEL_FOLDER}/{original.file}', 'inputs': [original.input],
            'rvc4': {'quantization_mode': 'INT8_INT16_MIXED', 'encodings': f'{MODEL_FOLDER}/encodings.json',
                     'normalize_io_encodings': False}}))
        result = subprocess.run(
            [docker, 'run', '--rm', '--network', 'none', '-e', 'LUXONIS_TELEMETRY_ENABLED=false',
             '-v', f'{source}:{MODEL_FOLDER}', '-v', f'{output}:{OUTPUT_FOLDER}', '-v', f'{crops.resolve()}:{CROP_FOLDER}:ro',
             IMAGE, 'convert', 'rvc4', '--path', f'{MODEL_FOLDER}/config.yaml', '--output-dir', 'result'],
            capture_output=True, text=True, encoding='utf-8', errors='replace')
        archive: Path | None = next(output.rglob('*.tar.xz'), None)
        if result.returncode != 0 or archive is None:
            logger.error(f'the compile failed ({result.returncode}): {(result.stdout + result.stderr)[-4000:]}')
            return 1
        shutil.copyfile(archive, target)
    logger.info(f'{target} ({target.stat().st_size / 1e6:.1f} MB), {len(images)} crops, {len(encodings)} convolutions '
                f'with encodings of their own, compiled in {time.perf_counter() - start:.0f} s')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="compile an OAK4 pose model in Docker into data/models")
    parser.add_argument('--models', default='data/models', help='the folder, the backend\'s model_path')
    parser.add_argument('--size', choices=ORIGINALS, default='l', help='the model: RTMPose-l or RTMPose-m')
    parser.add_argument('--crops', required=True, help='the folder of scripts/oak4_crops.py, with one folder a size')
    parser.add_argument('--docker', default='docker', help='the docker program')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    return compile_pose(Path(args.models), ORIGINALS[args.size], Path(args.crops) / args.size, args.docker)


if __name__ == '__main__':
    sys.exit(main())
