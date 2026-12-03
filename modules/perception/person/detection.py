from dataclasses import dataclass, field
from typing import Callable, TypeAlias

import numpy as np

from modules.utils import Rect

NO_BOX: int = 255           # a pixel of a detection's mask that shows none of its boxes


@dataclass(frozen=True)
class Detection:
    """The people found in one frame: boxes normalized to the frame, with their scores, and the
    frame's `timestamp` as it was submitted; empty for a frame the detector dropped. A detector with masks gives
    `mask`, uint8 (height, width) at its input's size over the whole frame, each pixel the index in `boxes` of the
    person it shows, `NO_BOX` none."""
    cam_id: int
    timestamp: float
    boxes: list[Rect] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    mask: np.ndarray | None = None


DetectionCallback: TypeAlias = Callable[[Detection], None]
