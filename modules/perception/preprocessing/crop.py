from dataclasses import dataclass
from typing import Callable, TypeAlias

import torch

from modules.pose import FrameDict
from modules.utils import Rect


@dataclass(frozen=True)
class Image:
    """GPU-resident cropped region for a single tracked pose.

    Format: float16 RGB CHW [0, 1].

    Attributes:
        crop:      Resized crop on GPU (3, H, W) float16 RGB CHW [0, 1]; None for a pose whose image was dropped
        ready:     Recorded on the crop stream after the crops are written; a model waits on it
                   (`stream.wait_event`) first, and it has passed for crops handed on finished. None for crops
                   already written.
        box:       The window the crop was cut at, uv on the camera image (rows down); None for a crop not cut
                   by the crop step.
        created_at: The birth of the crop's player (its tracklet's `created_at`); None when not given.
    """
    crop: torch.Tensor | None
    ready: torch.cuda.Event | None = None
    box: Rect | None = None
    created_at: float | None = None


CropImageDict: TypeAlias = dict[int, Image]
ImageCallback: TypeAlias = Callable[[FrameDict, CropImageDict], None]
SetCallback: TypeAlias = Callable[[FrameDict, CropImageDict, dict[int, float]], None]     # the poses, their crops, the capture time of each camera cut
AskedCallback: TypeAlias = Callable[[float, int, FrameDict | None], None]   # (timestamp, cam_id, the poses cut for that camera's image; None: not cut)
