"""The lens: an equidistant projection, the unit's own or the nominal one from `fov`, and the delivered frame's scale."""

import math


def degrees_per_pixel(fov: float, mode_width: int) -> float:
    """The angle (°) of one output column; `mode_width` is the un-cropped width `fov` is quoted for."""
    if mode_width <= 0:
        return 0.0
    return fov / float(mode_width)


def output_focal(fov: float, mode_width: int) -> float:
    """The delivered frame's focal length (px/rad), the same for its columns and its rows at the horizon."""
    dpp: float = degrees_per_pixel(fov, mode_width)
    return 1.0 / math.radians(dpp) if dpp > 0.0 else 0.0


def source_lens(src_size: tuple[int, int], mode_width: int, fov: float,
                lens: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
    """The lens in source pixels: (focal px/rad, cx, cy); the unit's own `lens` where it is known, else the nominal
    one, spanning `fov` across `mode_width` from the sensor's center."""
    if lens is not None:
        return lens
    src_w, src_h = src_size
    focal: float = mode_width / math.radians(fov) if fov > 0.0 and mode_width > 0 else 0.0
    # A frame of width W spans 0..W-1, so its center sits at (W-1)/2: that half pixel keeps the center on axis.
    return focal, (src_w - 1) / 2.0, (src_h - 1) / 2.0


def lens_field(focal: float, width: int) -> float:
    """The field (°) an equidistant lens of `focal` px/rad spans across `width` px."""
    return math.degrees(width / focal) if focal > 0.0 else float('nan')


def rectilinear_field(focal: float, cx: float, width: int) -> float:
    """The field (°) an undistorted frame of `focal` px and optical center `cx` spans across `width` px."""
    if focal <= 0.0:
        return float('nan')
    return math.degrees(math.atan((cx + 0.5) / focal) + math.atan((width - cx - 0.5) / focal))
