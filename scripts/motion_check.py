"""The motion's harness: the 2D Lucas–Kanade flow on a synthetic image moved a known distance a frame, on a portrait
and a landscape domain, with no app and no camera; whether it reads the move in L/s on both axes, whichever way the
domain lies and whatever the image's pixel size.

    .venv/Scripts/python scripts/motion_check.py

A blurred noise image, moved MOVE pixels a frame along x, then along y, at FPS; the motion's velocity over the
image's inside (MARGIN pixels in from each side) against the move in L, the move's pixels over the pixels an L spans
on that axis (the image's side over the domain's side in L). It runs on the GPU like the apps: run it only while no
app is running.
"""

from __future__ import annotations

import os
import sys

import cv2
import glfw
import numpy as np
from OpenGL.GL import glFinish

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor_harness as mh  # noqa: E402
from modules.flow import Domain, LucasKanadeFlow2D, LucasKanadeFlow2DSettings  # noqa: E402

FPS: float = 60.0
MOVE: int = 4               # pixels a frame
MARGIN: int = 32            # pixels in from each side, where the image moves in from outside
FRAMES: int = 4             # frames measured after the first pair
TOLERANCE: float = 0.03     # the read's share off the move that still passes
SIZES: tuple[tuple[str, Domain, int, int], ...] = (   # the domain, and the image on its 32-step, as the apps size it
    ('portrait', Domain(9 / 16), 448, 800),
    ('landscape', Domain(16 / 9), 800, 448),
)


def noise(width: int, height: int, seed: int = 1) -> np.ndarray:
    """A grey image with texture at every scale the pyramid reads: noise blurred by 2 pixels."""
    rng = np.random.default_rng(seed)
    grey = cv2.GaussianBlur(rng.random((height, width)).astype(np.float32), (0, 0), 2.0)
    grey = (grey - grey.min()) / max(float(np.ptp(grey)), 1e-6)
    return grey


def frame(canvas: np.ndarray, width: int, height: int, x: int, y: int) -> np.ndarray:
    """The `width` × `height` window of `canvas` at (`x`, `y`) as RGBA, row 0 at the bottom; y up as GL's v."""
    window = canvas[y:y + height, x:x + width]
    rgba = np.ones((height, width, 4), np.float32)
    rgba[..., 0] = rgba[..., 1] = rgba[..., 2] = window
    return rgba


def read(flow: LucasKanadeFlow2D, width: int, height: int) -> tuple[float, float]:
    """The mean velocity over the image's inside (L/s), x and y, y up."""
    velocity = mh.read_float(flow.velocity)[MARGIN:height - MARGIN, MARGIN:width - MARGIN]
    return float(velocity[..., 0].mean()), float(velocity[..., 1].mean())


def measure(domain: Domain, width: int, height: int, axis: int) -> tuple[float, float]:
    """The velocity read on `axis` (0 x, 1 y) and the move's own, L/s."""
    settings = LucasKanadeFlow2DSettings()
    settings.initialize()
    settings.use_mask = False
    settings.xy.threshold = 0.0         # the noise floor would take its pixels off the move
    flow = LucasKanadeFlow2D(settings, domain)
    flow.allocate(width, height)
    canvas = noise(width + MOVE * (FRAMES + 2), height + MOVE * (FRAMES + 2))
    reads: list[float] = []
    for i in range(FRAMES + 2):
        x, y = (i * MOVE, 0) if axis == 0 else (0, i * MOVE)
        image = mh.texture_of(frame(canvas, width, height, x, y))
        flow.set_input(image)
        flow.update(1.0 / FPS)
        if i >= 2:
            reads.append(read(flow, width, height)[axis])
        image.deallocate()
    glFinish()
    flow.deallocate()
    # The window moves +MOVE over the canvas, so the image moves MOVE the other way
    pixels_per_length: float = (width if axis == 0 else height) / domain.size[axis]
    expected: float = -MOVE / pixels_per_length * FPS
    return float(np.mean(reads)), expected


def main() -> int:
    window = mh.context()
    results = mh.Results(False)
    print(f"{'domain':>9} {'image':>9} {'axis':>4} {'read L/s':>9} {'move L/s':>9}")
    for name, domain, width, height in SIZES:
        for axis in (0, 1):
            read_speed, expected = measure(domain, width, height, axis)
            print(f"{name:>9} {f'{width}x{height}':>9} {'xy'[axis]:>4} {read_speed:9.4f} {expected:9.4f}")
            share: float = abs(read_speed) / abs(expected)      # the size: which way y is up is the texture's
            results.check(f'{name} {"xy"[axis]}', abs(share - 1.0) <= TOLERANCE, f'{share:.3f} of the move')
    glfw.destroy_window(window)
    glfw.terminate()
    print(f"{len(results.failed)} failed: {', '.join(results.failed)}" if results.failed else 'all checks passed')
    return 1 if results.failed else 0


if __name__ == '__main__':
    sys.exit(main())
