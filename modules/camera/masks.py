"""A camera's player masks of one frame."""

from dataclasses import dataclass, field

import numpy as np

NO_SLOT: int = 255                          # a mask's pixel that shows no picked player


@dataclass(frozen=True)
class CameraMasks:
    """A camera's player masks of one frame, as one message; one for every frame its detector ran on."""
    cam_id: int
    timestamp: float                        # its frame's capture, as `CameraFrame.timestamp`
    image: np.ndarray | None                # uint8 (h, w) over the frame: each pixel the slot of the player it shows, `NO_SLOT` none; None without a mask
    slots: frozenset[int]                   # the players found in the frame
    straightened: bool = field(kw_only=True)    # as the tracklets'
