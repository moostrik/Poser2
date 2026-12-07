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
from modules.flow import Domain, FlowUtil, Fluid2D, Fluid2DSettings, TimeStepMode  # noqa: E402
from modules.gl import Texture  # noqa: E402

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


# ---- The pressure wave ----

WAVE: list[str] = ['pressure.wave.enabled=1', 'pressure.solver=MULTIGRID', 'pressure.multigrid.cycles=4',
                   'pressure.reach=1']     # four V-cycles, as the 3D's: the solve's leftover is the convergence case's


def scalar(texture: Texture) -> np.ndarray:
    """A one-channel texture's values (H, W), row 0 at the bottom."""
    values = mh.read_float(texture).astype(np.float64)
    return values[..., 0] if values.ndim == 3 else values


def energy(fluid: Fluid2D, c: float, near: np.ndarray | None = None) -> float:
    """The wave's energy, ½ ∫ |u|² + P² / c², P the carried pressure after the last step, over `near` (all where
    None); L⁴/s²."""
    u = mh.read_float(fluid.velocity)[..., :2].astype(np.float64)
    p = scalar(fluid._carried_fbo)
    density = 0.5 * ((u * u).sum(axis=-1) + p * p / (c * c))
    cell = fluid._cell[0] * fluid._cell[1]
    return float((density[near] if near is not None else density).sum()) * cell


def prime(fluid: Fluid2D, velocity: np.ndarray, pressure: np.ndarray) -> None:
    """Start the wave from `velocity` (H, W, 2, L/s) and its pressure P (H, W, L²/s²): the carried pressures as steps
    of dt would have left them, P changing at −c² × the velocity's divergence: P, P one step back, and Π, Π one step
    back, half a step and one and a half behind P (pressure_wave.py)."""
    upload(fluid, velocity)
    fluid._divergence_fbo.begin()
    fluid._divergence_shader.use(fluid._velocity_fbo, fluid._simulation_obstacle_fbo, fluid._cell,
                                 has_obstacles=False, closed=fluid.settings.wall.name == 'CLOSED')
    fluid._divergence_fbo.end()
    c = fluid.settings.pressure.wave.speed
    change = -c * c * scalar(fluid._divergence_fbo) * fluid.dt          # P's change over a step
    values = np.stack([pressure, pressure - change, pressure - 0.5 * change, pressure - 1.5 * change], axis=-1)
    texture = mh.texture_of(values.astype(np.float32))
    FlowUtil.set(fluid._carried_fbo, texture)
    texture.deallocate()
    fluid._dt_last = fluid.dt
    fluid._wave_running = True


def ring(domain: Domain, fluid: Fluid2D, center: tuple[float, float]) -> tuple[float, float]:
    """The pressure ring's front along x and along y from `center`, L: on each axis's line, out from the center, the
    farthest peak of |P| above 2% of its largest, the leading lobe (the source's own pressure may be far larger)."""
    q = np.abs(scalar(fluid._carried_fbo))
    x, y = positions(domain, q.shape[1], q.shape[0])
    row = int(np.argmin(np.abs(y[:, 0] - center[1])))
    column = int(np.argmin(np.abs(x[0, :] - center[0])))
    fronts: list[float] = []
    for along, r, signed in ((q[row, :], np.abs(x[row, :] - center[0]), x[row, :] - center[0]),
                             (q[:, column], np.abs(y[:, column] - center[1]), y[:, column] - center[1])):
        out = signed >= 0.0                                     # one half-line: the other mirrors it
        line, distance = along[out], r[out]
        peaks = (line[1:-1] >= line[:-2]) & (line[1:-1] > line[2:]) & (line[1:-1] > 0.02 * line.max())
        fronts.append(float(distance[1:-1][peaks].max()))
    return fronts[0], fronts[1]


def point_push(domain: Domain, fluid: Fluid2D, radius: float) -> None:
    """A push outward from the middle, 0.3 L/s at `radius`, a Gaussian: the wave's source."""
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    r = np.hypot(x, y) + 1e-9
    speed = 0.3 * (r / radius) * np.exp(0.5 - 0.5 * (r / radius) ** 2)
    velocity = np.stack([speed * x / r, speed * y / r], axis=-1).astype(np.float32)
    upload(fluid, velocity)


FRONT_STEPS: dict[float, tuple[int, int]] = {1.0: (9, 18), 10.0: (1, 3)}     # the two frames the front is read at
# The push's radius, L: at 10 L/s a frame moves the front 0.17 L, and a push broader than 0.08 L leaves lobes too wide
# to place in the two frames the domain holds. BDF2 damps the parts of the push a frame cannot show, so what is left
# runs at about c.
FRONT_SOURCE: dict[float, float] = {1.0: 0.03, 10.0: 0.08}


def front(domain: Domain, c: float, overrides: list[str]) -> tuple[float, float]:
    """A point push's front, on x and on y: how far it moves between the two frames of FRONT_STEPS, to set against
    c × their gap, so the source's own size drops out; L."""
    fluid = fluid_at(domain, [*WAVE, f'pressure.wave.speed={c}', 'wall=CLOSED', *overrides])
    point_push(domain, fluid, FRONT_SOURCE[c])
    first, second = FRONT_STEPS[c]
    radii: list[tuple[float, float]] = []
    for step in range(1, second + 1):
        fluid.update(1.0 / FPS)
        if step in (first, second):
            glFinish()
            radii.append(ring(domain, fluid, (0.0, 0.0)))
    fluid.deallocate()
    return radii[1][0] - radii[0][0], radii[1][1] - radii[0][1]


def carried_front(domain: Domain, overrides: list[str]) -> tuple[float, float]:
    """A point push in a flow of 0.5 L/s along x, c 1 L/s, for 0.15 s: the ring's center's move along x, between its
    two crossings of y = 0, and the flow's own move, L."""
    fluid = fluid_at(domain, [*WAVE, 'pressure.wave.speed=1', 'wall=OPEN', *overrides])
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    r = np.hypot(x, y) + 1e-9
    radius = 0.03
    speed = 0.3 * (r / radius) * np.exp(0.5 - 0.5 * (r / radius) ** 2)
    velocity = np.stack([0.5 + speed * x / r, speed * y / r], axis=-1).astype(np.float32)
    upload(fluid, velocity)
    steps = 9
    for _ in range(steps):
        fluid.update(1.0 / FPS)
    glFinish()
    q = np.abs(scalar(fluid._carried_fbo))
    u = mh.read_float(fluid.velocity)[..., 0].astype(np.float64)
    fluid.deallocate()
    row = int(np.argmin(np.abs(y[:, 0])))
    line, across = q[row, :], x[row, :]
    shift = 0.5 * steps / FPS
    reach = 1.0 * steps / FPS + 0.06                    # the ring's radius at c 1 L/s, and its width
    left = across[np.argmax(line * (across < shift - 0.04) * (across > shift - reach))]
    right = across[np.argmax(line * (across > shift + 0.04) * (across < shift + reach))]
    flow = float(np.median(u[np.abs(y) > 0.3]))          # the flow away from the ring, as it is after the steps
    return float(0.5 * (left + right)), flow * steps / FPS


def plane_pulse(domain: Domain, fluid: Fluid2D, angle: float, start: float) -> None:
    """A plane pulse running along `angle` (radians from x), its middle at `start` L from the domain's middle along
    it, a tenth of c at its peak, so the water's own motion leaves it alone, 0.03 L wide: u = f n, P = c f, so it
    runs one way only."""
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    n = (np.cos(angle), np.sin(angle))
    s = x * n[0] + y * n[1] - start
    f = 0.1 * fluid.settings.pressure.wave.speed * np.exp(-0.5 * (s / 0.03) ** 2)
    velocity = np.stack([f * n[0], f * n[1]], axis=-1).astype(np.float32)
    prime(fluid, velocity, fluid.settings.pressure.wave.speed * f)


WALL_SPEED: float = 0.2     # L/s: the pulse, 0.03 L wide, lasts 9 frames, which BDF2 keeps


def wall_return(domain: Domain, closed: bool, angle: float, overrides: list[str]) -> float:
    """A plane pulse at WALL_SPEED against the walls, after it has met them: the amplitude left, the square root of its
    energy over the start's. `angle` 0 straight on, along the short axis, read in the band of the long axis the
    disturbances of the walls it grazes have not reached; else that angle from x, read over all."""
    fluid = fluid_at(domain, [*WAVE, f'pressure.wave.speed={WALL_SPEED}', f'wall={"CLOSED" if closed else "OPEN"}',
                              *overrides])
    half_x, half_y = domain.size[0] / 2.0, domain.size[1] / 2.0
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    if angle == 0.0:
        portrait: bool = domain.aspect < 1.0
        angle = 0.0 if portrait else np.pi / 2.0
        half_short, half_long = (half_x, half_y) if portrait else (half_y, half_x)
        start = half_short - 0.15
        seconds = 0.35                            # × 1 / c: met the wall 0.15 L on and, closed, back 0.2 L
        near = np.abs(y if portrait else x) < half_long - 0.45
    else:
        near = np.ones_like(x, dtype=bool)
        start = -0.1
        seconds = (half_x + half_y) / np.sqrt(2.0) + 0.25
    plane_pulse(domain, fluid, angle, start)
    glFinish()
    e0 = energy(fluid, WALL_SPEED, near)
    for _ in range(int(seconds / WALL_SPEED * FPS)):
        fluid.update(1.0 / FPS)
    glFinish()
    e1 = energy(fluid, WALL_SPEED, near)
    fluid.deallocate()
    return float(np.sqrt(e1 / max(e0, 1e-30)))


RIPPLE_SPEED: float = 0.372    # L/s, low_flow's wave.json
RIPPLES: tuple[float, ...] = (0.05, 0.1)    # the standing ripples' lengths, L


def bdf2_kept(c: float, length: float, seconds: float) -> float:
    """The energy BDF2 keeps of a wave `length` L long at `c` L/s over `seconds` of even 60 fps frames: the root of
    (3/2 − i c k dt) ρ² − 2ρ + 1/2 that holds the wave, squared, per frame."""
    turn = c * 2.0 * np.pi / length / FPS
    roots = np.roots([1.5 - 1j * turn, -2.0, 0.5])
    return float(np.abs(roots).max() ** (2.0 * seconds * FPS))


def ripple(domain: Domain, length: float, overrides: list[str]) -> float:
    """A standing ripple `length` L long at low_flow's c, walls closed, 0.001 L/s so the water's own motion leaves it
    alone: its energy after 1 s over the start's."""
    fluid = fluid_at(domain, [*WAVE, f'pressure.wave.speed={RIPPLE_SPEED}', 'wall=CLOSED', *overrides])
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    velocity = np.zeros((fluid.sim_height, fluid.sim_width, 2), np.float32)
    velocity[..., 0] = 0.001 * np.sin(2.0 * np.pi * x / length) * (np.abs(x) < domain.size[0] / 2.0 - 0.05)
    prime(fluid, velocity, np.zeros_like(x))
    glFinish()
    e0 = energy(fluid, RIPPLE_SPEED)
    for _ in range(int(FPS)):
        fluid.update(1.0 / FPS)
    glFinish()
    e1 = energy(fluid, RIPPLE_SPEED)
    fluid.deallocate()
    return e1 / max(e0, 1e-30)


def fade(domain: Domain, overrides: list[str]) -> float:
    """A point push at c 1 L/s, walls closed, after 1 s: the energy with `wave.fade_time` 0.5 s over without."""
    energies: list[float] = []
    for fade_time in (0.5, 0.0):
        fluid = fluid_at(domain, [*WAVE, 'pressure.wave.speed=1', f'pressure.wave.fade_time={fade_time}',
                                  'wall=CLOSED', *overrides])
        point_push(domain, fluid, 0.03)
        for _ in range(int(FPS)):
            fluid.update(1.0 / FPS)
        glFinish()
        energies.append(energy(fluid, 1.0))
        fluid.deallocate()
    return energies[0] / max(energies[1], 1e-30)


def changing_dt(domain: Domain, overrides: list[str]) -> float:
    """A point push at WALL_SPEED, a tenth of it at 0.03 L, stepped 2.5 s at a dt changing frame to frame (1/60, 1/40 s
    in turn) against at a fixed 1/48 s: the energy's ratio, 1 without a kick."""
    results: list[float] = []
    for steps in ([1.0 / 60.0, 1.0 / 40.0] * 60, [1.0 / 48.0] * 120):
        fluid = fluid_at(domain, [*WAVE, f'pressure.wave.speed={WALL_SPEED}', 'wall=CLOSED',
                                  'time.time_step=MEASURED', 'time.fps_smoothing=0', *overrides])
        x, y = positions(domain, fluid.sim_width, fluid.sim_height)
        r = np.hypot(x, y) + 1e-9
        speed = 0.1 * WALL_SPEED * (r / 0.03) * np.exp(0.5 - 0.5 * (r / 0.03) ** 2)
        upload(fluid, np.stack([speed * x / r, speed * y / r], axis=-1).astype(np.float32))
        for dt in steps:
            fluid.update(dt)
        glFinish()
        results.append(energy(fluid, WALL_SPEED))
        fluid.deallocate()
    return results[0] / max(results[1], 1e-30)


def large_c(domain: Domain, overrides: list[str]) -> float:
    """A smooth push along x, 0.3 L/s at its middle, 0.05 L wide, 5 steps, walls closed: the velocity at c 1000 L/s
    against the wave off, the largest difference over the largest speed."""
    velocities: list[np.ndarray] = []
    for wave in ([*WAVE, 'pressure.wave.speed=1000'], ['pressure.solver=MULTIGRID', 'pressure.reach=1']):
        fluid = fluid_at(domain, [*wave, 'wall=CLOSED', *overrides])
        x, y = positions(domain, fluid.sim_width, fluid.sim_height)
        velocity = np.zeros((fluid.sim_height, fluid.sim_width, 2), np.float32)
        velocity[..., 0] = 0.3 * np.exp(-0.5 * (x * x + y * y) / 0.05 ** 2)
        upload(fluid, velocity)
        for _ in range(5):
            fluid.update(1.0 / FPS)
        glFinish()
        velocities.append(mh.read_float(fluid.velocity)[..., :2].astype(np.float64))
        fluid.deallocate()
    return float(np.abs(velocities[0] - velocities[1]).max() / max(np.abs(velocities[1]).max(), 1e-12))


def convergence(domain: Domain, c: float, overrides: list[str]) -> float:
    """A push, open walls, at c (0 the wave off): the pressure after one V-cycle against after eight, the largest
    difference over the largest pressure."""
    pressures: list[np.ndarray] = []
    for cycles in (1, 8):
        wave = [*WAVE, f'pressure.wave.speed={c}'] if c > 0.0 else ['pressure.solver=MULTIGRID', 'pressure.reach=1']
        fluid = fluid_at(domain, [*wave, 'wall=OPEN', f'pressure.multigrid.cycles={cycles}', *overrides])
        x, y = positions(domain, fluid.sim_width, fluid.sim_height)
        velocity = np.zeros((fluid.sim_height, fluid.sim_width, 2), np.float32)
        velocity[..., 0] = np.where(x * x + y * y < 0.1 ** 2, 0.3, 0.0)
        upload(fluid, velocity)
        fluid.update(1.0 / FPS)
        glFinish()
        pressures.append(scalar(fluid.pressure))
        fluid.deallocate()
    return float(np.abs(pressures[0] - pressures[1]).max() / max(np.abs(pressures[1]).max(), 1e-30))


FLICKER_SETTINGS: list[str] = ['pressure.wave.speed=0.372', 'pressure.wave.fade_time=6.4', 'wall=CLOSED',
                               'slip_time=9.4']     # low_flow's wave.json
FLICKER_STEPS: int = 180        # 3 s pushed, the last FLICKER_READS frames read
FLICKER_READS: int = 30


FLICKER_BANDS: tuple[tuple[float, float], ...] = ((2.0, 8.0), (8.0, 32.0), (32.0, 128.0), (128.0, np.inf))  # cells


def band_part(change: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """The part of a field (H, W) whose waves are `band` cells long, from the shortest to the longest."""
    spectrum = np.fft.rfft2(change)
    ky = np.fft.fftfreq(change.shape[0])[:, None]
    kx = np.fft.rfftfreq(change.shape[1])[None, :]
    length = 1.0 / np.maximum(np.hypot(kx, ky), 1e-12)
    spectrum[~((length >= band[0]) & (length < band[1]))] = 0.0
    return np.fft.irfft2(spectrum, s=change.shape)


def flicker(domain: Domain, wave: bool, cycles: int, overrides: list[str]) -> tuple[float, list[tuple[float, float]]]:
    """A smooth push new every tick, a Gaussian 0.05 L across circling 0.2 L from the middle once a second, dragging
    the water toward 0.3 L/s along its path, at low_flow's wave: over the last frames, the change frame to frame of
    the velocity (rms, L/s), and per band of wavelengths (FLICKER_BANDS) its share of it and how it follows from frame
    to frame (the correlation of one frame's change with the next's: -1 flips its sign each frame, 1 keeps it)."""
    settings = [*WAVE, *FLICKER_SETTINGS] if wave else ['pressure.solver=MULTIGRID', 'pressure.reach=1',
                                                         *FLICKER_SETTINGS[2:]]
    fluid = fluid_at(domain, [*settings, f'pressure.multigrid.cycles={cycles}', *overrides])
    x, y = positions(domain, fluid.sim_width, fluid.sim_height)
    changes: list[np.ndarray] = []
    last: np.ndarray | None = None
    for step in range(FLICKER_STEPS):
        angle = 2.0 * np.pi * step / FPS
        cx, cy = 0.2 * np.cos(angle), 0.2 * np.sin(angle)
        weight = 0.5 * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / 0.025 ** 2)
        target = 0.3 * np.stack([-np.sin(angle) * np.ones_like(x), np.cos(angle) * np.ones_like(x)], axis=-1)
        v = mh.read_float(fluid.velocity)[..., :2].astype(np.float64)
        upload(fluid, (v + weight[..., None] * (target - v)).astype(np.float32))
        fluid.update(1.0 / FPS)
        if step >= FLICKER_STEPS - FLICKER_READS - 1:
            glFinish()
            u = mh.read_float(fluid.velocity)[..., :2].astype(np.float64)
            if last is not None:
                changes.append(u - last)
            last = u
    fluid.deallocate()
    rms = float(np.sqrt(np.mean([np.mean(c * c) for c in changes])))
    bands: list[tuple[float, float]] = []
    for band in FLICKER_BANDS:
        parts = [np.stack([band_part(c[..., i], band) for i in range(2)], axis=-1) for c in changes]
        share = float(np.sqrt(np.mean([np.mean(p * p) for p in parts]))) / max(rms, 1e-30)
        follows = [float(np.sum(a * b) / max(np.sqrt(np.sum(a * a) * np.sum(b * b)), 1e-30))
                   for a, b in zip(parts[:-1], parts[1:])]
        bands.append((share, float(np.mean(follows))))
    return rms, bands


WAVE_CASES: tuple[str, ...] = ('front', 'carried', 'walls', 'ripple', 'fade', 'dt', 'large', 'convergence', 'flicker')


def wave_checks(results: mh.Results, overrides: list[str], cases: set[str]) -> None:
    """The pressure wave's cases on each domain, those named in `cases`."""
    for name, domain in DOMAINS:
        for c in ((1.0, 10.0) if 'front' in cases else ()):
            moved = dict(zip('xy', front(domain, c, overrides)))
            expected = c * (FRONT_STEPS[c][1] - FRONT_STEPS[c][0]) / FPS
            print(f'{name:>9} front c {c:g}: x {moved["x"]:.4f} y {moved["y"]:.4f} L, c t {expected:.4f}',
                  flush=True)
            # at 10 L/s a frame moves the front 0.17 L: only the long axis holds two frames
            for axis in ('xy' if c < 5.0 else 'yx'[domain.aspect > 1.0]):
                results.check(f'{name} front c {c:g} {axis}', abs(moved[axis] / expected - 1.0) <= 0.1,
                              f'{moved[axis] / expected:.3f} of c t')
        if 'carried' in cases:
            moved, expected = carried_front(domain, overrides)
            print(f'{name:>9} carried: the ring moved {moved:.4f} L, {expected:.4f} expected', flush=True)
            results.check(f'{name} carried with a flow', abs(moved / expected - 1.0) <= 0.2,
                          f'{moved / expected:.3f} of U t')
        for closed in ((True, False) if 'walls' in cases else ()):
            for angle in (0.0, np.pi / 4.0):
                left = wall_return(domain, closed, angle, overrides)
                wall = 'closed' if closed else 'open'
                print(f'{name:>9} {wall} wall at {np.degrees(angle):.0f}°: {left:.3f} of the amplitude left', flush=True)
                if closed:
                    results.check(f'{name} {wall} {np.degrees(angle):.0f}° reflects', left >= 0.8, f'{left:.3f}')
                elif angle == 0.0:
                    results.check(f'{name} {wall} 0° lets it out', left <= 0.05, f'{left:.3f}')
                else:
                    results.check(f'{name} {wall} 45° returns about 17%', left <= 0.3, f'{left:.3f}')
        for length in (RIPPLES if 'ripple' in cases else ()):
            kept, expected = ripple(domain, length, overrides), bdf2_kept(RIPPLE_SPEED, length, 1.0)
            print(f'{name:>9} ripple {length:g} L at {RIPPLE_SPEED:g} L/s: energy kept {kept:.3f} over 1 s, '
                  f'BDF2 {expected:.3f}', flush=True)
            results.check(f'{name} ripple {length:g} L as BDF2 keeps it', abs(kept - expected) <= 0.1,
                          f'{kept:.3f}, BDF2 {expected:.3f}')
        if 'fade' in cases:
            faded = fade(domain, overrides)
            print(f'{name:>9} fade_time 0.5 s: energy after 1 s {faded:.5f} of without', flush=True)
            results.check(f'{name} fade_time settles it', faded <= 0.01, f'{faded:.5f}')
        if 'dt' in cases:
            ratio = changing_dt(domain, overrides)
            print(f'{name:>9} changing dt: energy {ratio:.3f} of the fixed step\'s', flush=True)
            results.check(f'{name} changing dt, no kick', abs(ratio - 1.0) <= 0.05, f'{ratio:.3f}')
        if 'large' in cases:
            difference = large_c(domain, overrides)
            print(f'{name:>9} c 1000, closed: velocity off today\'s by {difference:.5f} of its largest', flush=True)
            results.check(f'{name} c very large, closed = today', difference <= 0.01, f'{difference:.5f}')
        for c in ((0.0, 1.0, 1000.0) if 'convergence' in cases else ()):
            gap = convergence(domain, c, overrides)
            label = f'c {c:g}' if c > 0.0 else 'no wave'
            print(f'{name:>9} open, {label}: one V-cycle off eight by {gap:.4f} of the largest pressure', flush=True)
        for wave, cycles in (((False, 1), (True, 1), (True, 4)) if 'flicker' in cases else ()):
            rms, bands = flicker(domain, wave, cycles, overrides)
            label = f'wave, {cycles} V-cycle{"s" if cycles > 1 else ""}' if wave else 'no wave'
            parts = ', '.join(f'{low:g}-{high:g} cells {share:.3f} ({follows:+.2f})'
                              for (low, high), (share, follows) in zip(FLICKER_BANDS, bands))
            print(f'{name:>9} flicker, {label}: change frame to frame {rms:.5f} L/s; share (frame to next): {parts}',
                  flush=True)


def main() -> int:
    assert __doc__ is not None
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--wave', nargs='*', choices=WAVE_CASES, help='only these of the pressure wave\'s cases')
    args = parser.parse_args()
    window = mh.context()
    results = mh.Results(False)
    if args.wave is None:
        base_checks(results, args.set)
    wave_checks(results, args.set, set(args.wave or WAVE_CASES))
    glfw.destroy_window(window)
    glfw.terminate()
    print(f"{len(results.failed)} failed: {', '.join(results.failed)}" if results.failed else 'all checks passed')
    return 1 if results.failed else 0


def base_checks(results: mh.Results, overrides: list[str]) -> None:
    """The carry and the push on each domain."""
    pushes: dict[str, tuple[float, float]] = {}
    print(f"{'domain':>9} {'case':>8} {'read':>8} {'expected':>9}")
    for name, domain in DOMAINS:
        for axis in (0, 1):
            moved = carry(domain, axis, overrides)
            print(f"{name:>9} {'carry ' + 'xy'[axis]:>8} {moved:8.4f} {0.1:9.4f}", flush=True)
            results.check(f'{name} carry {"xy"[axis]}', abs(moved / 0.1 - 1.0) <= TOLERANCE, f'{moved / 0.1:.3f} of 0.1 L')
        pushes[name] = push(domain, overrides)
        print(f"{name:>9} {'push':>8} {pushes[name][0]:8.4f} L/s, spread x / y {pushes[name][1]:.3f}", flush=True)
    (speed_p, spread_p), (speed_l, spread_l) = pushes['portrait'], pushes['landscape']
    results.check('push speed, landscape / portrait', abs(speed_l / speed_p - 1.0) <= TOLERANCE, f'{speed_l / speed_p:.3f}')
    results.check('push spread, landscape / portrait', abs(spread_l / spread_p - 1.0) <= TOLERANCE, f'{spread_l / spread_p:.3f}')


if __name__ == '__main__':
    sys.exit(main())
