"""The 2D fluid's harness: `Fluid2D` on known fields, with no app and no camera, its fields read back and measured in
L, on a portrait and a landscape domain.

    .venv/Scripts/python scripts/fluid_2d_check.py [--set path=value ...]

The fluid at low_flow's sizes, its grid 1080 × 1920 and its density 2160 × 3840, turned for the landscape domain;
the field defaults otherwise, still water, stepped at a fixed 60 fps. Per domain:

    carry     a dye blob 0.05 L across carried by a uniform 0.2 L/s along x, then y, the pressure off, for 0.5 s:
              its center's move in L against 0.1 L
    push      a disk 0.1 L in radius pushed at 0.3 L/s along x, one step of the projection, its reach local
              (`pressure.reach` 0.02) so the walls do not enter: the mean speed over the disk's square, 2 radii each
              way, and the speed's spread along x over y, in L; both the same on the two domains

It runs on the GPU like the apps: run it only while no app is running.
"""

from __future__ import annotations

import os
import sys
from argparse import ArgumentParser
from enum import Enum

import glfw
import numpy as np
from OpenGL.GL import glFinish

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor_harness as mh  # noqa: E402
from modules.flow import Domain, Fluid2D, Fluid2DSettings, TimeStepMode  # noqa: E402

FPS: float = 60.0
GRID: tuple[int, int] = (1080, 1920)        # low_flow's, portrait
DENSITY: tuple[int, int] = (2160, 3840)     # the output's, portrait
DOMAINS: tuple[tuple[str, Domain], ...] = (('portrait', Domain(9 / 16)), ('landscape', Domain(16 / 9)))
TOLERANCE: float = 0.02     # the share two reads may differ by, or a read from its expected value


def fluid_settings(overrides: list[str]) -> Fluid2DSettings:
    """The field defaults at a fixed 60 fps, and the settings changed by path (`path=value`)."""
    settings = Fluid2DSettings()
    settings.initialize()
    settings.time.time_step = TimeStepMode.FIXED
    settings.time.fixed_fps = FPS
    for item in overrides:
        path, value = item.split('=', 1)
        target = settings
        *groups, name = path.split('.')
        for group in groups:
            target = getattr(target, group)
        current = getattr(target, name)
        if isinstance(current, bool):
            setattr(target, name, value in ('1', 'true', 'True'))
        elif isinstance(current, Enum):                     # an enum, by its name
            setattr(target, name, type(current)[value])
        else:
            setattr(target, name, type(current)(float(value)))
    return settings


def fluid_at(domain: Domain, overrides: list[str]) -> Fluid2D:
    """The fluid on `domain`, its grid and density at low_flow's sizes, turned where the domain lies landscape."""
    turned: bool = domain.aspect > 1.0
    grid = GRID[::-1] if turned else GRID
    density = DENSITY[::-1] if turned else DENSITY
    fluid = Fluid2D(fluid_settings([f'width={grid[0]}', f'height={grid[1]}', *overrides]), domain)
    fluid.allocate(*density)
    fluid.update(1.0 / FPS)         # the deferred walls applied, dt set
    fluid.reset()
    return fluid


def positions(domain: Domain, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Each texel's center in L from the domain's middle, x and y, row 0 at the bottom as GL has it."""
    size_x, size_y = domain.size
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return ((x + 0.5) / width - 0.5) * size_x, ((y + 0.5) / height - 0.5) * size_y


def upload(fluid: Fluid2D, velocity: np.ndarray | None = None, density: np.ndarray | None = None) -> None:
    """Set the velocity (H, W, 2, L/s) and the density's amount (H, W) at their textures' sizes."""
    if velocity is not None:
        values = np.zeros((*velocity.shape[:2], 4), np.float32)
        values[..., :2] = velocity
        texture = mh.texture_of(values)
        fluid.set_velocity(texture)
        texture.deallocate()
    if density is not None:
        values = np.repeat(density[..., None], 4, axis=-1).astype(np.float32)
        texture = mh.texture_of(values)
        fluid.set_density(texture)
        texture.deallocate()


def center(domain: Domain, amount: np.ndarray) -> np.ndarray:
    """The amount's center in L, x and y."""
    x, y = positions(domain, amount.shape[1], amount.shape[0])
    mass = max(float(amount.sum()), 1e-12)
    return np.array([float((amount * x).sum()) / mass, float((amount * y).sum()) / mass])


def carry(domain: Domain, axis: int, overrides: list[str]) -> float:
    """How far a dye blob moves in 0.5 s along a uniform 0.2 L/s on `axis`, L."""
    fluid = fluid_at(domain, ['pressure.enabled=0', 'wall=OPEN', *overrides])
    velocity = np.zeros((fluid.sim_height, fluid.sim_width, 2), np.float32)
    velocity[..., axis] = 0.2
    density_texture = fluid.density
    x, y = positions(domain, density_texture.width, density_texture.height)
    blob = np.exp(-(x * x + y * y) / (2.0 * 0.025 ** 2)).astype(np.float32)
    upload(fluid, velocity, blob)
    start = center(domain, mh.read_float(fluid.density)[..., 3])
    for _ in range(int(0.5 * FPS)):
        upload(fluid, velocity)             # held uniform: no wall reaches the blob in 0.5 s
        fluid.update(1.0 / FPS)
    glFinish()
    moved = center(domain, mh.read_float(fluid.density)[..., 3]) - start
    fluid.deallocate()
    return float(moved[axis])


def push(domain: Domain, overrides: list[str]) -> tuple[float, float]:
    """A disk pushed along x, one projected step: the mean speed over its square and the spread along x over y."""
    fluid = fluid_at(domain, ['pressure.reach=0.02', 'wall=CLOSED', *overrides])
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    velocity = np.zeros((fluid.sim_height, fluid.sim_width, 2), np.float32)
    velocity[..., 0] = np.where(x * x + y * y < 0.1 ** 2, 0.3, 0.0)
    upload(fluid, velocity)
    fluid.update(1.0 / FPS)
    glFinish()
    v = mh.read_float(fluid.velocity)
    fluid.deallocate()
    speed = np.hypot(v[..., 0], v[..., 1]).astype(np.float64)
    near = (np.abs(x) < 0.2) & (np.abs(y) < 0.2)
    mass = max(float(speed[near].sum()), 1e-12)
    spread_x = np.sqrt(float((speed * x * x)[near].sum()) / mass)
    spread_y = np.sqrt(float((speed * y * y)[near].sum()) / mass)
    return float(speed[near].mean()), spread_x / max(spread_y, 1e-12)


def main() -> int:
    assert __doc__ is not None
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    window = mh.context()
    results = mh.Results(False)
    pushes: dict[str, tuple[float, float]] = {}
    print(f"{'domain':>9} {'case':>8} {'read':>8} {'expected':>9}")
    for name, domain in DOMAINS:
        for axis in (0, 1):
            moved = carry(domain, axis, args.set)
            print(f"{name:>9} {'carry ' + 'xy'[axis]:>8} {moved:8.4f} {0.1:9.4f}", flush=True)
            results.check(f'{name} carry {"xy"[axis]}', abs(moved / 0.1 - 1.0) <= TOLERANCE, f'{moved / 0.1:.3f} of 0.1 L')
        pushes[name] = push(domain, args.set)
        print(f"{name:>9} {'push':>8} {pushes[name][0]:8.4f} L/s, spread x / y {pushes[name][1]:.3f}", flush=True)
    (speed_p, spread_p), (speed_l, spread_l) = pushes['portrait'], pushes['landscape']
    results.check('push speed, landscape / portrait', abs(speed_l / speed_p - 1.0) <= TOLERANCE, f'{speed_l / speed_p:.3f}')
    results.check('push spread, landscape / portrait', abs(spread_l / spread_p - 1.0) <= TOLERANCE, f'{spread_l / spread_p:.3f}')
    glfw.destroy_window(window)
    glfw.terminate()
    print(f"{len(results.failed)} failed: {', '.join(results.failed)}" if results.failed else 'all checks passed')
    return 1 if results.failed else 0


if __name__ == '__main__':
    sys.exit(main())
