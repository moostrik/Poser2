"""Export RVM (Robust Video Matting) to ONNX: a crop of any size in, its alpha matte at that size out.

The graph resizes the crop to the network's fixed size, runs the network there, and brings the matte back to the crop's
size with RVM's refiner (its deep guided filter), guided by the full crop. Only the matte (`pha`) is an output; the
foreground is not. The crop's height and width and the batch are dynamic; the network's size and its recurrent states'
are fixed.

Usage:
    python tools/models/export_rvm_to_onnx.py --checkpoint data/models/base/rvm_mobilenetv3.pth --output data/models/rvm_mobilenetv3_640x480_fp16.onnx
    python tools/models/export_rvm_to_onnx.py ... --refiner-fp32       # the refiner in FP32 inside the FP16 graph
"""
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Add model directory to path (rvm must be imported as package to support relative imports)
sys.path.insert(0, 'data/models/base')
from rvm.model import MattingNetwork  # noqa: E402

INPUT_NAMES: list[str] = ['src', 'r1i', 'r2i', 'r3i', 'r4i']
OUTPUT_NAMES: list[str] = ['pha', 'r1o', 'r2o', 'r3o', 'r4o']


class CropMatting(nn.Module):
    """RVM on a crop of any size: the network at (`height`, `width`), the refiner back to the crop's size."""

    def __init__(self, model: MattingNetwork, height: int, width: int, refiner_fp32: bool) -> None:
        super().__init__()
        self.model = model
        self.size: tuple[int, int] = (height, width)
        self.refiner_fp32: bool = refiner_fp32
        if refiner_fp32:
            self.model.refiner.float()

    def forward(self, src: Tensor, r1: Tensor, r2: Tensor, r3: Tensor, r4: Tensor) -> tuple[Tensor, ...]:
        m = self.model
        src_sm: Tensor = F.interpolate(src, size=self.size, mode='bilinear', align_corners=False)
        f1, f2, f3, f4 = m.backbone(src_sm)
        f4 = m.aspp(f4)
        hid, *rec = m.decoder(src_sm, f1, f2, f3, f4, r1, r2, r3, r4)
        fgr_residual, pha = m.project_mat(hid).split([3, 1], dim=-3)
        if self.refiner_fp32:
            pha = self._refine(src.float(), src_sm.float(), fgr_residual.float(), pha.float(), hid.float()).to(src.dtype)
        else:
            pha = self._refine(src, src_sm, fgr_residual, pha, hid)
        return (pha.clamp(0., 1.), *rec)

    def _refine(self, fine_src: Tensor, base_src: Tensor, base_fgr: Tensor, base_pha: Tensor, base_hid: Tensor) -> Tensor:
        """`DeepGuidedFilterRefiner.forward_single_frame`'s matte alone: its fourth channel, the only one brought to the
        crop's size."""
        refiner = self.model.refiner
        base_x = torch.cat([base_src, base_src.mean(1, keepdim=True)], dim=1)
        base_y = torch.cat([base_fgr, base_pha], dim=1)
        mean_x = refiner.box_filter(base_x)
        mean_y = refiner.box_filter(base_y)
        cov_xy = refiner.box_filter(base_x * base_y) - mean_x * mean_y
        var_x = refiner.box_filter(base_x * base_x) - mean_x * mean_x
        A = refiner.conv(torch.cat([cov_xy, var_x, base_hid], dim=1))
        b = mean_y - A * mean_x
        size = fine_src.shape[2:]
        A = F.interpolate(A[:, 3:4], size, mode='bilinear', align_corners=False)
        b = F.interpolate(b[:, 3:4], size, mode='bilinear', align_corners=False)
        return A * fine_src.mean(1, keepdim=True) + b


def load_model(checkpoint_path: str, height: int, width: int, fp32: bool, refiner_fp32: bool) -> CropMatting:
    """The checkpoint as `CropMatting` on the GPU, in eval mode, FP16 unless `fp32`."""
    model = MattingNetwork(variant='mobilenetv3', refiner='deep_guided_filter').eval()
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model = model.cuda()
    if not fp32:
        model = model.half()
    return CropMatting(model, height, width, refiner_fp32).eval()


def zero_states(batch: int, height: int, width: int, dtype: torch.dtype) -> list[Tensor]:
    """The recurrent states of a new player at the network's size: (channels, downscale) of r1..r4."""
    return [torch.zeros((batch, c, height // s, width // s), dtype=dtype, device='cuda')
            for c, s in ((16, 2), (20, 4), (40, 8), (64, 16))]


def export_rvm_to_onnx(checkpoint_path: str, output_path: str, height: int = 640, width: int = 480, batch: int = 3,
                       opset_version: int = 17, fp32: bool = False, refiner_fp32: bool = False,
                       simplify: bool = True) -> bool:
    """Export RVM to ONNX: the network at `height` x `width`, the crop's size and the batch dynamic."""
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return False
    dtype = torch.float32 if fp32 else torch.float16
    print(f"RVM -> ONNX: network {height}x{width}, {'FP32' if fp32 else 'FP16'}"
          f"{', refiner FP32' if refiner_fp32 and not fp32 else ''}, opset {opset_version}: {output_path}")

    model = load_model(checkpoint_path, height, width, fp32, refiner_fp32)
    # A crop of another size than the network's, so the graph keeps both resizes
    src = torch.rand(batch, 3, height * 5 // 4, width * 5 // 4, dtype=dtype, device='cuda')
    states = zero_states(batch, height, width, dtype)
    with torch.no_grad():
        torch.onnx.export(
            model, (src, *states), output_path,
            export_params=True, opset_version=opset_version, do_constant_folding=True, dynamo=False,
            input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
            dynamic_axes={'src': {0: 'batch', 2: 'height', 3: 'width'}, 'pha': {0: 'batch', 2: 'height', 3: 'width'},
                          **{name: {0: 'batch'} for name in INPUT_NAMES[1:] + OUTPUT_NAMES[1:]}})

    import onnx
    if simplify:
        from onnxsim import simplify as onnx_simplify
        simplified, check = onnx_simplify(onnx.load(output_path))
        if check:
            onnx.save(simplified, output_path)
        else:
            print("Simplification did not validate: the graph is kept as exported")
    onnx.checker.check_model(onnx.load(output_path))
    print(f"Written: {output_path} ({Path(output_path).stat().st_size / 1024 / 1024:.1f} MB)")
    return True


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='RVM checkpoint (.pth)')
    parser.add_argument('--output', required=True, help='ONNX file to write')
    parser.add_argument('--height', type=int, default=640, help="the network's input height (default 640)")
    parser.add_argument('--width', type=int, default=480, help="the network's input width (default 480)")
    parser.add_argument('--batch', type=int, default=3, help='the batch traced at; it is dynamic in the graph')
    parser.add_argument('--opset', type=int, default=17)
    parser.add_argument('--fp32', action='store_true', help='FP32 weights instead of FP16')
    parser.add_argument('--refiner-fp32', action='store_true', help='the refiner in FP32 inside an FP16 graph')
    parser.add_argument('--no-simplify', action='store_true')
    args = parser.parse_args()

    sys.exit(0 if export_rvm_to_onnx(args.checkpoint, args.output, args.height, args.width, args.batch, args.opset,
                                     args.fp32, args.refiner_fp32, not args.no_simplify) else 1)
