"""Boxes and keypoints as they are in the frame mirrored left to right (`mirror`)."""

import numpy as np

from modules.utils import Rect


def mirror_roi(roi: Rect) -> Rect:
    """A normalized box in the frame mirrored left to right."""
    return Rect(1.0 - roi.x - roi.width, roi.y, roi.width, roi.height)


def mirror_keypoints(keypoints: np.ndarray | None) -> np.ndarray | None:
    """Keypoints (N, 3) with x mirrored; the labels stay the model's."""
    if keypoints is None:
        return None
    mirrored: np.ndarray = keypoints.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]
    return mirrored


def flip_v_roi(roi: Rect) -> Rect:
    """A normalized box in the frame flipped top to bottom: the panoramic tracker's row model's, until it goes."""
    return Rect(roi.x, 1.0 - roi.y - roi.height, roi.width, roi.height)
