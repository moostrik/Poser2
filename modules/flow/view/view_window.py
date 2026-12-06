"""The view's window on the camera image, as plain geometry.

The window is uv on the camera image with rows down (`Rect`, x and y its top left corner), as the image and the
aligned depth are both on the image's view, and as a texture's `draw(src=…)` and `DepthUpscale` take it.
"""

import math

from modules.utils import Rect
from ..domain import Domain


def fixed_window(center_x: float, center_y: float, height: float, output_aspect: float, cam_aspect: float) -> Rect:
    """A window of the camera image (uv, y down) centered at (`center_x`, `center_y`), `height` of the
    image's height tall, `output_aspect` wide over tall; `cam_aspect` is the image's width over its height."""
    width: float = height * output_aspect / cam_aspect
    return Rect(center_x - width / 2.0, center_y - height / 2.0, width, height)


def view_span(window: Rect, fov: float, domain: Domain) -> float:
    """The metres one L spans per metre of depth: the window's share of the camera image's horizontal field of view
    `fov` (degrees) over the view's width in L, the window cut to `domain`; 0 without a field of view."""
    return window.width * 2.0 * math.tan(math.radians(fov) / 2.0) / domain.size[0] if fov > 0.0 else 0.0


def depth_step(window: Rect, grid_size: tuple[int, int]) -> tuple[float, float]:
    """The uv between two of the depth's own samples in the view, for a depth on the camera image at `grid_size`
    (width, height); (0, 0) while the window or the grid has no size."""
    width, height = grid_size
    if window.width <= 0.0 or window.height <= 0.0 or width <= 0 or height <= 0:
        return (0.0, 0.0)
    return (1.0 / width / window.width, 1.0 / height / window.height)


def view_per_depth_pixel(window: Rect, grid_height: int, view_height: int) -> float:
    """The view's rows one row of the depth's grid spans; 1 while the window or the grid has no size."""
    depth_rows: float = window.height * grid_height
    return view_height / depth_rows if depth_rows > 0.0 else 1.0
