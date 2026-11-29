"""Boxes and keypoints as they are in the frame mirrored left to right (`mirror`)."""

import numpy as np

from modules.utils import Rect

# The COCO keypoints in the order of their mirror image: the nose, then each left and right pair swapped
MIRRORED_ORDER: list[int] = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def mirror_roi(roi: Rect) -> Rect:
    """A normalized box in the frame mirrored left to right."""
    return Rect(1.0 - roi.x - roi.width, roi.y, roi.width, roi.height)


def mirror_keypoints(keypoints: np.ndarray | None) -> np.ndarray | None:
    """COCO keypoints (17, 3) in the frame mirrored left to right: x mirrored, each left joint the right one."""
    if keypoints is None:
        return None
    mirrored: np.ndarray = keypoints[MIRRORED_ORDER]
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    return mirrored
