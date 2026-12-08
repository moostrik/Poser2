"""The 3D fluid's injections at each pixel's z position against the z blur they should fill: the largest difference.

A 2D source of ones goes into a volume by `InjectDensity3D` and `InjectAmount3D` (ADD, strength 0.05, so no cell passes 1), each column at its
z position, half the columns without one (nothing goes in there); each cell should hold the body's share of it,
the gaussian's area between its faces over its length, divided by its whole area, as ADD is a source with a
total of 1 (z_blur.glsl). Without a z position bound nothing goes in.
No app: a hidden window gives the GL context.

    python scripts/injection_check.py
"""

import math
import sys
from pathlib import Path

import numpy as np
from OpenGL.GL import GL_FLOAT, GL_R16F, GL_RG, GL_RG32F, GL_RGBA, GL_RGBA16F, GL_TEXTURE_2D, glBindTexture, glFinish, glTexImage2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from modules.gl import Texture, Texture3D  # noqa: E402
from modules.flow import DensityBlend  # noqa: E402
from modules.flow.fluid_3d.shaders import InjectDensity3D, InjectAmount3D  # noqa: E402
from depth_velocity_compare import context  # noqa: E402


def texture(array: np.ndarray, internal_format: int) -> Texture:
    h, w, channels = array.shape
    result = Texture()
    result.allocate(w, h, internal_format)
    glBindTexture(GL_TEXTURE_2D, result.tex_id)
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, w, h, 0, GL_RG if channels == 2 else GL_RGBA, GL_FLOAT,
                 np.ascontiguousarray(array, dtype=np.float32))
    glBindTexture(GL_TEXTURE_2D, 0)
    return result


def z_blur_cells(center: float, sigma: float, layers: int) -> np.ndarray:
    """Each layer's share of a body at `center` with sigma `sigma` (shares of the depth), as z_blur.glsl gives a
    source: the profile averaged over the cell, divided by its area (σ √2π), a total of 1."""
    middle: float = (0.5 + center * (layers - 1)) / layers
    faces = np.arange(layers + 1) / layers
    cdf = np.array([0.5 * (1.0 + math.erf((f - middle) / (sigma * math.sqrt(2.0)))) for f in faces])
    return np.diff(cdf) * layers       # the area over a cell of 1 / layers, over the whole area


def main() -> None:
    context(False, 64, 64)
    w, h, layers, sigma, strength = 24, 16, 24, 0.04, 0.05
    rng = np.random.default_rng(3)
    places = rng.uniform(0.0, 1.0, (h, w))
    weights = np.where(np.arange(w)[None, :] % 2 == 0, rng.uniform(0.2, 1.0, (h, w)), 0.0)    # odd columns: none
    z_position = texture(np.stack((places * weights, weights), -1), GL_RG32F)
    source = texture(np.ones((h, w, 4)), GL_RGBA16F)
    expected = np.stack([np.stack([z_blur_cells(places[y, x], sigma, layers) * (weights[y, x] > 0.0) for x in range(w)])
                         for y in range(h)]) * strength   # (h, w, layers); a column without a z position holds nothing
    expected = np.where(expected < 0.001, 0.0, expected)      # a share below this is skipped

    passed = True
    add: int = int(DensityBlend.ADD)
    inject = InjectDensity3D()
    inject.allocate()
    volume = Texture3D()
    volume.allocate(w, h, layers, GL_RGBA16F)
    volume.clear()
    inject.use(source, source, volume, sigma, strength, add, 0.0, False, z_position)
    glFinish()
    got = volume.read_to_numpy()
    assert got is not None
    diff = float(np.abs(np.moveaxis(got[..., 3], 0, -1) - expected).max())
    passed &= diff < 5e-3
    print(f"inject, density at each column's z position: max diff {diff:.2e} {'ok' if diff < 5e-3 else 'FAIL'}")

    amount = InjectAmount3D()
    amount.allocate()
    finer = Texture3D()
    finer.allocate(w, h, layers, GL_R16F)
    finer.clear()
    amount.use(source, source, finer, sigma, strength, add, 0.0, z_position=z_position)
    glFinish()
    got = finer.read_to_numpy()
    assert got is not None
    diff = float(np.abs(np.moveaxis(got, 0, -1) - expected).max())
    passed &= diff < 5e-3
    print(f"inject amount at each column's z position: max diff {diff:.2e} {'ok' if diff < 5e-3 else 'FAIL'}")

    volume.clear()
    inject.use(source, source, volume, sigma, strength, add, 0.0, False)
    glFinish()
    got = volume.read_to_numpy()
    assert got is not None
    diff = float(np.abs(got[..., 3]).max())
    passed &= diff < 5e-3
    print(f"inject without a z position, nothing in: max {diff:.2e} {'ok' if diff < 5e-3 else 'FAIL'}")
    print('all ok' if passed else 'FAILED')
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
