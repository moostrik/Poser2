"""Build a TensorRT engine of RVM's ONNX model (`export_rvm_to_onnx.py`): a crop of any size within a range in, its
alpha matte at that size out.

The engine's precision is the ONNX model's (TensorRT builds strongly typed). Its one optimization profile spans the
crop sizes `--min-crop` to `--max-crop` (width x height), tuned at `--opt-crop`; the same size three times builds an
engine for that crop size alone. The recurrent states take the network's size, read from the model.

Usage:
    python tools/models/export_rvm_onnx_to_trt.py --onnx data/models/rvm_mobilenetv3_640x480_fp16.onnx --output apps/low_flow/data/models/rvm_mobilenetv3_640x480_fp16.trt --opt-batch 1 --max-batch 1
"""

import argparse
import sys
from pathlib import Path

import onnx
import tensorrt as trt

STATES: tuple[tuple[str, int, int], ...] = (('r1i', 16, 2), ('r2i', 20, 4), ('r3i', 40, 8), ('r4i', 64, 16))  # name, channels, downscale


def network_size(onnx_path: str) -> tuple[int, int]:
    """The network's (width, height), from the fixed shape of its first recurrent state (half the network's size)."""
    for value in onnx.load(onnx_path, load_external_data=False).graph.input:
        if value.name == 'r1i':
            dims = value.type.tensor_type.shape.dim
            return dims[3].dim_value * 2, dims[2].dim_value * 2
    raise ValueError(f"{onnx_path}: no input r1i")


def size(text: str) -> tuple[int, int]:
    """'600x800' as (600, 800): width x height."""
    width, height = text.lower().split('x')
    return int(width), int(height)


def convert_rvm_to_tensorrt(onnx_path: str, output_path: str, min_crop: tuple[int, int], opt_crop: tuple[int, int],
                            max_crop: tuple[int, int], min_batch: int = 1, opt_batch: int = 3, max_batch: int = 3,
                            optimization_level: int = 5, timing_cache: str | None = None, workspace_gb: int = 8) -> bool:
    if not Path(onnx_path).exists():
        print(f"ONNX file not found: {onnx_path}")
        return False
    width, height = network_size(onnx_path)
    print(f"RVM ONNX -> TensorRT {trt.__version__}: {onnx_path} -> {output_path}")
    print(f"  network {width}x{height}, crops {min_crop[0]}x{min_crop[1]} .. {opt_crop[0]}x{opt_crop[1]} .. "
          f"{max_crop[0]}x{max_crop[1]}, batch {min_batch}/{opt_batch}/{max_batch}, optimization level {optimization_level}")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)   # strongly typed: the precision is the ONNX model's (TensorRT 11)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(f"  {parser.get_error(i)}")
        return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.builder_optimization_level = optimization_level
    cache_bytes: bytes = Path(timing_cache).read_bytes() if timing_cache and Path(timing_cache).exists() else b''
    cache = config.create_timing_cache(cache_bytes)
    config.set_timing_cache(cache, ignore_mismatch=False)

    profile = builder.create_optimization_profile()
    profile.set_shape('src', (min_batch, 3, min_crop[1], min_crop[0]), (opt_batch, 3, opt_crop[1], opt_crop[0]),
                      (max_batch, 3, max_crop[1], max_crop[0]))
    for name, channels, scale in STATES:
        state = (channels, height // scale, width // scale)
        profile.set_shape(name, (min_batch, *state), (opt_batch, *state), (max_batch, *state))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("Build failed")
        return False
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_bytes(bytes(serialized))
    if timing_cache:
        Path(timing_cache).write_bytes(bytes(cache.serialize()))
    print(f"Written: {output_path} ({Path(output_path).stat().st_size / 1024 / 1024:.1f} MB)")
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--onnx', required=True, help='RVM ONNX file')
    parser.add_argument('--output', required=True, help='engine file to write')
    parser.add_argument('--min-crop', type=size, default=(384, 512), help='smallest crop, WxH (default 384x512)')
    parser.add_argument('--opt-crop', type=size, default=(600, 800), help='crop the engine is tuned at, WxH (default 600x800)')
    parser.add_argument('--max-crop', type=size, default=(1080, 1440), help='largest crop, WxH (default 1080x1440)')
    parser.add_argument('--min-batch', type=int, default=1)
    parser.add_argument('--opt-batch', type=int, default=3)
    parser.add_argument('--max-batch', type=int, default=3)
    parser.add_argument('--optimization-level', type=int, default=5, help="TensorRT's builder optimization level, 0..5 (default 5)")
    parser.add_argument('--timing-cache', default=None, help='a timing cache file, read and written')
    parser.add_argument('--workspace', type=int, default=8, help='workspace in GB')
    args = parser.parse_args()

    sys.exit(0 if convert_rvm_to_tensorrt(args.onnx, args.output, args.min_crop, args.opt_crop, args.max_crop,
                                          args.min_batch, args.opt_batch, args.max_batch, args.optimization_level,
                                          args.timing_cache, args.workspace) else 1)
