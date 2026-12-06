"""The fluid's isotropy over stretched cells: a swirl in the image plane (about z) and one in depth (about y),
the same size in L, left alone; whether the one in depth keeps its round shape and its speed as the one
across does, and what the projection leaves of the divergence. With --landscape on a landscape domain, its grid
turned, so a run of each shows the same swirl doing the same in L whichever way the domain lies.

    python scripts/isotropy_check.py [--seconds 2] [--landscape] [--set path=value ...]

deep_flow's settings file (`maccormack_check.fluid_settings`), still water, no vorticity, no fade: each swirl a Rankine
vortex 0.1 L in radius, 0.3 L/s at its edge, about the box's middle, read within 0.25 L of its axis (its tail out to
the walls is the box's shape, not the swirl's). Each half second, per swirl:

    kept      its mean speed over the start's
    aspect    the spread of its speed along its two axes, in L, the first over the second: 1 round
    residual  the divergence's mean |·| after the step's projection, per second
"""

import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import cast

import OpenGL
OpenGL.ERROR_CHECKING = False
import numpy as np
from OpenGL.GL import GL_RED, GL_RGBA, GL_FLOAT, GL_TEXTURE_3D, glBindTexture, glFinish, glGetTexImage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import monitor_harness as mh  # noqa: E402
import maccormack_check as mc  # noqa: E402
from modules.flow import Advection, Domain, Fluid3D  # noqa: E402

FPS: float = 60.0
RADIUS: float = 0.1         # L
EDGE_SPEED: float = 0.3     # L/s
NEAR: float = 0.25          # L each way from the axis the swirl is measured over, inside the box's shortest half


def read(texture, channels: int) -> np.ndarray:
    glBindTexture(GL_TEXTURE_3D, texture.tex_id)
    data = cast(bytes, glGetTexImage(GL_TEXTURE_3D, 0, GL_RGBA if channels == 4 else GL_RED, GL_FLOAT))
    glBindTexture(GL_TEXTURE_3D, 0)
    return np.frombuffer(data, np.float32).reshape(texture.depth, texture.height, texture.width, channels).copy()


def rankine(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The swirl's two components at offsets `a`, `b` (L) from its axis."""
    r = np.sqrt(a * a + b * b) + 1e-9
    speed = EDGE_SPEED * np.where(r < RADIUS, r / RADIUS, RADIUS / r)
    return -speed * b / r, speed * a / r


def swirl_faces(cells: tuple[int, int, int], cell: tuple[float, float, float], plane: str) -> np.ndarray:
    """The swirl on the faces (d + 1, h + 1, w + 1, 4), positions in L: a texel's x, y, z the faces on its
    cell's left, bottom and front. `plane` 'xy' about z, 'xz' about y."""
    w, h, d = cells
    z, y, x = np.mgrid[0:d + 1, 0:h + 1, 0:w + 1].astype(np.float64)
    center = (0.5 * w * cell[0], 0.5 * h * cell[1], 0.5 * d * cell[2])
    faces = np.zeros((d + 1, h + 1, w + 1, 4), np.float32)
    def at(fx, fy, fz):       # a face's place in L, from its index's offsets
        return fx * cell[0] - center[0], fy * cell[1] - center[1], fz * cell[2] - center[2]
    if plane == 'xy':
        px, py, _ = at(x, y + 0.5, z + 0.5)
        faces[..., 0] = rankine(px, py)[0]
        px, py, _ = at(x + 0.5, y, z + 0.5)
        faces[..., 1] = rankine(px, py)[1]
    else:
        px, _, pz = at(x, y + 0.5, z + 0.5)
        faces[..., 0] = rankine(px, pz)[0]
        px, _, pz = at(x + 0.5, y + 0.5, z)
        faces[..., 2] = rankine(px, pz)[1]
    faces[:, :, 0, 0] = faces[:, :, w, 0] = 0.0
    faces[:, 0, :, 1] = faces[:, h, :, 1] = 0.0
    faces[0, :, :, 2] = faces[d, :, :, 2] = 0.0
    return faces


def measure(fluid: Fluid3D, plane: str) -> tuple[float, float]:
    """The swirl's mean speed and its aspect: its speed's spread along its two axes, in L."""
    v = read(fluid._velocity, 4)
    d, h, w, _ = v.shape
    cell = fluid._cell
    z, y, x = np.mgrid[0:d, 0:h, 0:w].astype(np.float64)
    px, py, pz = (x + 0.5 - 0.5 * w) * cell[0], (y + 0.5 - 0.5 * h) * cell[1], (z + 0.5 - 0.5 * d) * cell[2]
    speed = np.linalg.norm(v[..., :3], axis=-1).astype(np.float64)
    first, second = (px, py) if plane == 'xy' else (px, pz)
    near = (np.abs(first) < NEAR) & (np.abs(second) < NEAR)     # the swirl, not its tail out to the walls
    mass = max(float(speed[near].sum()), 1e-12)
    spread = [float(np.sqrt((speed * a * a)[near].sum() / mass)) for a in (first, second)]
    return float(speed[near].mean()), spread[0] / max(spread[1], 1e-12)


def residual(fluid: Fluid3D) -> float:
    fluid._divergence_shader.use(fluid._faces.volume, fluid._obstacle, fluid._divergence_vol, fluid._cell,
                                 has_obstacles=fluid._has_obstacles, closed=fluid._closed)
    glFinish()
    return float(np.mean(np.abs(read(fluid._divergence_vol, 1))))


def main() -> None:
    assert __doc__ is not None
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seconds', type=float, default=2.0)
    parser.add_argument('--landscape', action='store_true', help='a 16:9 domain, its grid turned')
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    mh.context()
    calm = ['vorticity.strength_1=0', 'vorticity.strength_2=0', 'vorticity.strength_3=0', 'velocity.fade_time=0', 'velocity.evaporation_time=0', 'viscosity.viscosity=0']
    settings = mc.fluid_settings(Advection.SEMI_LAGRANGIAN, [])
    domain: Domain = mc.DOMAIN
    turned: list[str] = []
    if args.landscape:
        domain = Domain(1.0 / mc.DOMAIN.aspect)
        turned = [f'width={settings.height}', f'height={settings.width}']
    print(f"{'plane':>5} {'t s':>5} {'kept':>6} {'aspect':>7} {'residual':>9}")
    for plane in ('xy', 'xz'):
        fluid = Fluid3D(mc.fluid_settings(Advection.SEMI_LAGRANGIAN, calm + turned + args.set), domain)
        fluid.allocate(*((1920, 1080) if args.landscape else (1080, 1920)))
        fluid.update(1.0 / FPS)
        faces = swirl_faces(fluid._cells, fluid._cell, plane)
        mc.upload(fluid._faces.volume, faces)
        fluid._faces_to_centers()
        glFinish()
        start, _ = measure(fluid, plane)
        for i in range(int(args.seconds * FPS) + 1):
            if i % int(FPS / 2) == 0:
                speed, aspect = measure(fluid, plane)
                print(f'{plane:>5} {i / FPS:5.1f} {speed / max(start, 1e-12):6.3f} {aspect:7.3f} {residual(fluid) if i else float("nan"):9.4f}', flush=True)
            fluid.update(1.0 / FPS)
        print(f'{plane}: {fluid._cells} cells, a cell {tuple(round(c, 5) for c in fluid._cell)} L')
        fluid.deallocate()


if __name__ == '__main__':
    main()
