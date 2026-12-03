"""Export a YOLO person detector to ONNX for the PC detector (`modules/perception/person`).

YOLOv8n from the weights the OAK-D blobs were built from (`data/models/base/yolov8n.pt`), at the wide blob's input size;
YOLO26n and YOLO26n-seg from Ultralytics' COCO weights (`data/models/base/yolo26n.pt`, `yolo26n-seg.pt`), the OAK4
camera's detectors, at the OAK4 sizes.
Each with a dynamic batch, so one run takes every camera's frame of a round; the size is in the file's `imgsz`
metadata, which `export_yolo_onnx_to_trt.py` reads. The input is RGB in [0, 1].

YOLOv8n goes through ultralytics' own export: (N, 4 + 80, candidates), center x, center y, width and height in input
pixels, then the classes' scores. YOLO26n's one-to-one head, the camera's (OAK4.md), is exported as `OneToOneHead`
decodes it: (N, 4 + 80, candidates), x0, y0, x1, y1 in input pixels, then the classes' scores; it needs no
suppression, which `person/decode.py` keeps. YOLO26n-seg's adds its masks as the camera's archive gives them
(`OneToOneSegmentHead`): `masks` (N, 32, candidates), each candidate's coefficients, and `protos` (N, 32, height / 4,
width / 4), the prototypes they weigh.
ultralytics is not a dependency of the apps: run this once with it added for the call.

Usage (from the repo root, on a PC with the venv):
    uv run --with ultralytics python tools/models/export_yolo_to_onnx.py
    uv run --with ultralytics python tools/models/export_yolo_to_onnx.py --weights data/models/base/yolo26n.pt --output data/models/yolo26n_coco_640x512.onnx --width 640 --height 512
    uv run --with ultralytics python tools/models/export_yolo_to_onnx.py --weights data/models/base/yolo26n-seg.pt --output data/models/yolo26n_seg_coco_640x512.onnx --width 640 --height 512

The output is committed under data/models (LFS) like the pose models; the detector finds it by its
size, the `resolution` setting.
"""
import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
from torch import nn
from ultralytics import YOLO


class OneToOneHead(nn.Module):
    """A YOLO26 `Detect` head's one-to-one branch, its boxes decoded to corners in input pixels, as the camera's archive
    decodes them: (N, 4 + classes, candidates)."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.nc, self.nl, self.stride = head.nc, head.nl, head.stride
        self.cv2, self.cv3 = head.one2one_cv2, head.one2one_cv3
        self.f, self.i = head.f, head.i         # where the model's forward finds its inputs

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        bs: int = x[0].shape[0]
        distances = torch.cat([self.cv2[i](x[i]).view(bs, 4, -1) for i in range(self.nl)], 2)
        scores = torch.cat([self.cv3[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], 2).sigmoid()
        points, strides = [], []
        for i, stride in enumerate(self.stride):
            h, w = x[i].shape[2:]
            sy, sx = torch.meshgrid(torch.arange(h, dtype=x[i].dtype) + 0.5, torch.arange(w, dtype=x[i].dtype) + 0.5, indexing='ij')
            points.append(torch.stack((sx, sy), -1).view(-1, 2))
            strides.append(torch.full((h * w, 1), float(stride), dtype=x[i].dtype))
        anchors, scale = torch.cat(points).T.unsqueeze(0), torch.cat(strides).T
        left_top, right_bottom = distances.chunk(2, 1)
        boxes = torch.cat((anchors - left_top, anchors + right_bottom), 1) * scale
        return torch.cat((boxes, scores), 1)


class OneToOneSegmentHead(nn.Module):
    """A YOLO26-seg `Segment26` head's one-to-one branch: `OneToOneHead`'s boxes and scores, each candidate's mask
    coefficients (N, 32, candidates), and the prototypes (N, 32, height / 4, width / 4)."""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.detect: OneToOneHead = OneToOneHead(head)
        self.nl, self.cv4, self.proto = head.nl, head.one2one_cv4, head.proto
        self.f, self.i = head.f, head.i         # where the model's forward finds its inputs

    def forward(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs: int = x[0].shape[0]
        coefficients = torch.cat([self.cv4[i](x[i]).view(bs, self.cv4[i][-1].out_channels, -1) for i in range(self.nl)], 2)
        return self.detect(x), coefficients, self.proto(x, return_semantic=False)


def export(weights: str, output: str, width: int, height: int, opset: int) -> None:
    model = YOLO(weights)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    if getattr(model.model.model[-1], 'one2one_cv2', None) is not None:
        export_one_to_one(model, output, width, height, opset)
    else:
        # ultralytics writes <weights stem>.onnx next to the weights; dynamic = batch, height and width
        exported = model.export(format='onnx', imgsz=(height, width), dynamic=True, simplify=True, opset=opset, half=False)
        shutil.move(str(exported), output)
    print(f"Exported {weights} to {output} at {width}x{height} (in the imgsz metadata), opset {opset}, dynamic batch")


def export_one_to_one(model: YOLO, output: str, width: int, height: int, opset: int) -> None:
    """A YOLO26 model with its one-to-one head (`OneToOneHead`, `OneToOneSegmentHead` with masks), the batch dynamic."""
    network = model.model.float().eval()
    head = network.model[-1]
    masks: bool = getattr(head, 'one2one_cv4', None) is not None
    network.model[-1] = OneToOneSegmentHead(head) if masks else OneToOneHead(head)     # before fuse(), which drops the other branch
    network.fuse()
    outputs: list[str] = ['output0', 'masks', 'protos'] if masks else ['output0']
    with torch.no_grad():
        torch.onnx.export(network, torch.zeros(1, 3, height, width), output, opset_version=opset, dynamo=False,
                          input_names=['images'], output_names=outputs,
                          dynamic_axes={name: {0: 'batch'} for name in ['images', *outputs]})
    exported = onnx.load(output)
    onnx.helper.set_model_props(exported, {'imgsz': json.dumps([height, width]), 'names': json.dumps(model.names)})
    onnx.checker.check_model(exported)
    onnx.save(exported, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', default='data/models/base/yolov8n.pt')
    parser.add_argument('--output', default='data/models/yolov8n_coco_512x448.onnx')
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=448)
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()
    export(args.weights, args.output, args.width, args.height, args.opset)
