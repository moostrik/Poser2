"""YOLO26-seg's masks: each kept box's mask from its coefficients and the prototypes, as the camera's parser makes
them: the mask's logits brought up to the input's size, a pixel the box's where it is inside the box and its
probability above one half; where boxes' masks overlap the higher score's."""

import torch
import torch.nn.functional as F

from .detection import NO_BOX


def index_mask(coefficients: torch.Tensor, protos: torch.Tensor, boxes: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """The masks of one image's kept boxes, by score, highest first, as one uint8 map (height, width), each pixel the
    index of its box, `NO_BOX` none: `coefficients` (M, 32) the boxes', `protos` (32, h, w) the image's prototypes,
    `boxes` (M, 4) x0, y0, x1, y1 in input pixels. On the tensors' device and stream."""
    if len(boxes) == 0:
        return torch.full((height, width), NO_BOX, dtype=torch.uint8, device=protos.device)
    logits: torch.Tensor = (coefficients.float() @ protos.float().flatten(1)).view(-1, *protos.shape[1:])
    logits = F.interpolate(logits.unsqueeze(0), size=(height, width), mode='bilinear', align_corners=False)[0]
    xs: torch.Tensor = torch.arange(width, device=protos.device, dtype=torch.float32) + 0.5
    ys: torch.Tensor = torch.arange(height, device=protos.device, dtype=torch.float32) + 0.5
    b: torch.Tensor = boxes.float()
    inside_x: torch.Tensor = (xs[None] >= b[:, 0:1]) & (xs[None] < b[:, 2:3])          # (M, width)
    inside_y: torch.Tensor = (ys[None] >= b[:, 1:2]) & (ys[None] < b[:, 3:4])          # (M, height)
    shown: torch.Tensor = (logits > 0.0) & inside_y[:, :, None] & inside_x[:, None, :]  # sigmoid above one half
    first: torch.Tensor = shown.to(torch.uint8).argmax(0).to(torch.uint8)               # the highest score that shows it
    return torch.where(shown.any(0), first, torch.full_like(first, NO_BOX))
