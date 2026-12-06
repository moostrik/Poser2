from dataclasses import dataclass
from typing import Callable, Protocol, TypeAlias

import torch

from modules.pose import FrameDict
from modules.settings import Field
from modules.utils import Rect


class CropSettings(Protocol):
    """The settings a crop is cut by, its model's: the margin around each box (a fraction of it)."""
    padding: Field[float]


class CropModel(Protocol):
    """The model a crop is cut for: the players it runs at most in one batch, and the sets of its turn
    (`ScheduledRunner`)."""
    max_batch: int

    def is_due(self, index: int) -> bool: ...


@dataclass(frozen=True, eq=False)
class Crop:
    """One crop the crop step cuts of every player, for one model; each is its own, compared by identity.

    Attributes:
        settings: The model's settings, which hold the padding; the key the crop's callbacks are registered by.
        width:    The model's input width (pixels).
        height:   The model's input height (pixels).
        model:    The model, which says its largest batch and the sets of its turn; None for every set, up to `max_players`.
    """
    settings: CropSettings
    width: int
    height: int
    model: CropModel | None = None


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
SetCallback: TypeAlias = Callable[[FrameDict | None, CropImageDict, dict[int, float]], None]     # the poses cut (None: not cut), their crops, the capture time of each camera of the set
