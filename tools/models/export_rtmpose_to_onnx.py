"""Export MMPose's RTMPose-m 256x192 (17 keypoints) to ONNX, without MMPose: the network is written here in torch.

A tool run once a model is added:
    python tools/models/export_rtmpose_to_onnx.py --checkpoint data/models/base/<checkpoint>.pth --output data/models/rtmpose-m_256x192.onnx

The checkpoint is read as weights only. The output takes ImageNet-normalized RGB crops (batch, 3, 256, 192) and gives
`simcc_x` and `simcc_y`, as `rtmpose-l_384x288.onnx` does.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
import torch.nn.functional as F
from numpy._core import multiarray
from torch import nn

WIDTH: int = 192
HEIGHT: int = 256
KEYPOINTS: int = 17


class History:
    """Stands in for mmengine's HistoryBuffer, a training log in the checkpoint that is not read."""
    def __setstate__(self, state) -> None:
        pass


# What the checkpoint holds besides its weights, so that it loads as weights only: numpy arrays and the training log
SAFE: list = [(multiarray._reconstruct, 'numpy.core.multiarray._reconstruct'),
              (multiarray.scalar, 'numpy.core.multiarray.scalar'), np.ndarray, np.dtype,
              (History, 'mmengine.logging.history_buffer.HistoryBuffer'),
              *(type(np.dtype(t)) for t in ('f2', 'f4', 'f8', 'b1', 'u1', 'u2', 'i2', 'i4', 'i8'))]


class ConvBlock(nn.Module):
    """A convolution, its batch norm and SiLU; the names are the checkpoint's."""
    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.conv(x)))


class DepthwiseSeparable(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise_conv = ConvBlock(channels, channels, 5, groups=channels)
        self.pointwise_conv = ConvBlock(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class Block(nn.Module):
    def __init__(self, channels: int, identity: bool) -> None:
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, 3)
        self.conv2 = DepthwiseSeparable(channels)
        self.identity: bool = identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return out + x if self.identity else out


class ChannelAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.hardsigmoid(self.fc(F.adaptive_avg_pool2d(x, 1)))


class CspLayer(nn.Module):
    def __init__(self, channels: int, blocks: int, identity: bool) -> None:
        super().__init__()
        half: int = channels // 2
        self.main_conv = ConvBlock(channels, half, 1)
        self.short_conv = ConvBlock(channels, half, 1)
        self.final_conv = ConvBlock(channels, channels, 1)
        self.blocks = nn.Sequential(*(Block(half, identity) for _ in range(blocks)))
        self.attention = ChannelAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        joined = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1)
        return self.final_conv(self.attention(joined))


class Spp(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBlock(channels, channels // 2, 1)
        self.conv2 = ConvBlock(channels * 2, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [F.max_pool2d(x, size, 1, size // 2) for size in (5, 9, 13)], dim=1))


class CspNext(nn.Module):
    """CSPNeXt-m, its last stage's output."""
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(ConvBlock(3, 24, 3, 2), ConvBlock(24, 24, 3), ConvBlock(24, 48, 3))
        self.stage1 = nn.Sequential(ConvBlock(48, 96, 3, 2), CspLayer(96, 2, True))
        self.stage2 = nn.Sequential(ConvBlock(96, 192, 3, 2), CspLayer(192, 4, True))
        self.stage3 = nn.Sequential(ConvBlock(192, 384, 3, 2), CspLayer(384, 4, True))
        self.stage4 = nn.Sequential(ConvBlock(384, 768, 3, 2), Spp(768), CspLayer(768, 2, False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))


class ScaleNorm(nn.Module):
    """x over its L2 norm, the norm written as its square, its sum and its root, as the PC's model has it."""
    def __init__(self, size: int) -> None:
        super().__init__()
        self.scale: float = size ** -0.5
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.sqrt(torch.sum(x * x, dim=2, keepdim=True)) * self.scale
        return x / norm.clamp(min=1e-5) * self.g


class Scale(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class Gau(nn.Module):
    """The gated attention unit over the keypoints."""
    def __init__(self, size: int = 256, s: int = 128, expansion: int = 2) -> None:
        super().__init__()
        self.e: int = size * expansion
        self.s: int = s
        self.ln = ScaleNorm(size)
        self.uv = nn.Linear(size, 2 * self.e + s, bias=False)
        self.o = nn.Linear(self.e, size, bias=False)
        self.gamma = nn.Parameter(torch.zeros(2, s))
        self.beta = nn.Parameter(torch.zeros(2, s))
        self.res_scale = Scale(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v, base = torch.split(F.silu(self.uv(self.ln(x))), [self.e, self.e, self.s], dim=2)
        base = base.unsqueeze(2) * self.gamma[None, None] + self.beta
        q, k = torch.unbind(base, dim=2)
        kernel = F.relu(torch.bmm(q, k.permute(0, 2, 1)) / self.s ** 0.5)
        return self.res_scale(x) + self.o(u * torch.bmm(kernel * kernel, v))


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        flat: int = (HEIGHT // 32) * (WIDTH // 32)
        self.final_layer = nn.Conv2d(768, KEYPOINTS, 7, 1, 3)
        self.mlp = nn.Sequential(ScaleNorm(flat), nn.Linear(flat, 256, bias=False))
        self.gau = Gau()
        self.cls_x = nn.Linear(256, WIDTH * 2, bias=False)
        self.cls_y = nn.Linear(256, HEIGHT * 2, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.gau(self.mlp(torch.flatten(self.final_layer(x), 2)))
        return self.cls_x(features), self.cls_y(features)


class RtmPose(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CspNext()
        self.head = Head()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(self.backbone(x))


def load(checkpoint: Path) -> RtmPose:
    """The network with the checkpoint's weights, every one of them used."""
    with torch.serialization.safe_globals(SAFE):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    model = RtmPose().eval()
    model.load_state_dict(state, strict=True)
    return model


def export(checkpoint: Path, output: Path) -> None:
    """Writes the checkpoint's ONNX, and checks its outputs against the network's."""
    model = load(checkpoint)
    dummy = torch.randn(1, 3, HEIGHT, WIDTH)
    torch.onnx.export(model, (dummy,), str(output), opset_version=11, do_constant_folding=True, dynamo=False,
                      input_names=['input'], output_names=['simcc_x', 'simcc_y'],
                      dynamic_axes={name: {0: 'batch'} for name in ('input', 'simcc_x', 'simcc_y')})
    onnx.checker.check_model(onnx.load(output))
    session = onnxruntime.InferenceSession(str(output), providers=['CPUExecutionProvider'])
    batch = torch.randn(2, 3, HEIGHT, WIDTH)
    with torch.no_grad():
        expected = model(batch)
    found = session.run(None, {'input': batch.numpy()})
    off: float = max(float(np.abs(np.asarray(f) - e.numpy()).max()) for f, e in zip(found, expected))
    print(f'{output} ({output.stat().st_size / 1e6:.1f} MB), off the network by {off:.2g} at most')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export RTMPose-m 256x192 to ONNX')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
    sys.exit(0)
