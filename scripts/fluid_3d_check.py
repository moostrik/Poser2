"""The 3D fluid's harness: `Fluid3D` on known fields, with no app and no camera, its fields read back and measured in
L: the pressure wave's cases, the 2D's (`fluid_2d_check.py --wave`) in the box.

    .venv/Scripts/python scripts/fluid_3d_check.py [--wave CASE ...] [--set path=value ...]

The fluid at deep_flow's grid, 288 × 512 × 64 cells in a box 1 × 16/9 × 1 L, the field defaults otherwise, still
water, stepped at a fixed 60 fps, the fine density and the particles off (they carry nothing back). The cases:

    front     a point push's front at c 1 L/s along x, y and z, and at 10 L/s along y, against c t
    carried   a point push in a flow of 0.5 L/s along x: the ring's move against the flow's
    walls     a plane pulse at 0.2 L/s against closed walls and open ones, straight on and at 45°: the amplitude left;
              the z walls closed, which a wave along them does not see, so the x and y walls are measured alone
    ripple    standing ripples 0.05 and 0.1 L long at low_flow's 0.372 L/s: their energy kept over 1 s against BDF2's
    fade      `wave.fade_time` 0.5 s: the energy after 1 s against without
    dt        a dt changing frame to frame against a fixed one: the energy's ratio
    large     c 1000 L/s, closed: the velocity against the wave off

It runs on the GPU like the apps: run it only while no app is running.
"""

from __future__ import annotations

import os
import sys
from argparse import ArgumentParser
from enum import Enum

import OpenGL
OpenGL.ERROR_CHECKING = False   # as launcher.py runs the app
import glfw
import numpy as np
from OpenGL.GL import GL_FLOAT, GL_RGBA, GL_TEXTURE_3D, glBindTexture, glFinish, glTexSubImage3D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor_harness as mh  # noqa: E402
from modules.flow import Domain, Fluid3D, Fluid3DSettings, TimeStepMode  # noqa: E402
from modules.gl import Texture3D  # noqa: E402

FPS: float = 60.0
GRID: tuple[int, int, int] = (288, 512, 64)     # deep_flow's settings file
DOMAIN: Domain = Domain(9 / 16)                 # deep_flow's
DEPTH: float = 1.0                              # the box's depth, L (`depth_ratio`)
WAVE: list[str] = ['pressure.wave.enabled=1', 'pressure.solver=MULTIGRID', 'pressure.multigrid.cycles=4', 'pressure.reach=1']


class ZClosed(Fluid3D):
    """The fluid with its z walls closed whatever `wall` says: a plane wave along them does not see them."""

    @property
    def _closed(self) -> tuple[bool, bool, bool]:
        closed: bool = super()._closed[0]
        return (closed, closed, True)


def fluid_settings(overrides: list[str]) -> Fluid3DSettings:
    """The field defaults at deep_flow's grid and a fixed 60 fps, and the settings changed by path (`path=value`)."""
    settings = Fluid3DSettings()
    settings.initialize()
    settings.time.time_step = TimeStepMode.FIXED
    settings.time.fixed_fps = FPS
    for item in [f'width={GRID[0]}', f'height={GRID[1]}', f'depth={GRID[2]}', f'depth_ratio={DEPTH}',
                 'fine_density.enabled=0', 'particles.enabled=0', *overrides]:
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


def fluid_at(overrides: list[str], z_closed: bool = False) -> Fluid3D:
    """The fluid at deep_flow's grid, its wave's volumes made, still."""
    fluid = (ZClosed if z_closed else Fluid3D)(fluid_settings(overrides), DOMAIN)
    fluid.allocate(1080, 1920)
    fluid.update(1.0 / FPS)         # the deferred walls applied, the wave's volumes made, dt set
    fluid.reset()
    glFinish()
    return fluid


def box() -> tuple[float, float, float]:
    width, height = DOMAIN.size
    return (width, height, DEPTH)


def cell() -> tuple[float, float, float]:
    sides = box()
    return (sides[0] / GRID[0], sides[1] / GRID[1], sides[2] / GRID[2])


def centers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each cell's center in L from the box's middle, x, y and z, (D, H, W) each."""
    w, h, d = GRID
    sides = box()
    z, y, x = np.mgrid[0:d, 0:h, 0:w].astype(np.float64)
    return ((x + 0.5) / w - 0.5) * sides[0], ((y + 0.5) / h - 0.5) * sides[1], ((z + 0.5) / d - 0.5) * sides[2]


def face_positions(axis: int) -> list[np.ndarray]:
    """The positions of component `axis`'s faces in L from the box's middle, (D + 1, H + 1, W + 1) each."""
    w, h, d = GRID
    sides = box()
    z, y, x = np.mgrid[0:d + 1, 0:h + 1, 0:w + 1].astype(np.float64)
    position = [x + 0.5, y + 0.5, z + 0.5]
    position[axis] -= 0.5
    return [(p / n - 0.5) * side for p, n, side in zip(position, (w, h, d), sides)]


def set_faces(fluid: Fluid3D, velocity) -> None:
    """The faces set to `velocity(x, y, z)` (L/s, three arrays) at each component's own faces."""
    faces = np.zeros((GRID[2] + 1, GRID[1] + 1, GRID[0] + 1, 4), np.float32)
    for axis in range(3):
        faces[..., axis] = velocity(*face_positions(axis))[axis]
    glBindTexture(GL_TEXTURE_3D, fluid._faces.volume.tex_id)
    glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, GRID[0] + 1, GRID[1] + 1, GRID[2] + 1, GL_RGBA, GL_FLOAT, faces)
    glBindTexture(GL_TEXTURE_3D, 0)


def scalar(volume: Texture3D) -> np.ndarray:
    """A one-channel volume's values (D, H, W)."""
    glFinish()
    values = volume.read_to_numpy()
    assert values is not None
    values = values.astype(np.float64)
    return values[..., 0] if values.ndim == 4 else values


def cell_velocity(fluid: Fluid3D) -> np.ndarray:
    """The cells' velocity (D, H, W, 3), each component the mean of its cell's two faces, L/s."""
    glFinish()
    faces = fluid._faces.volume.read_to_numpy()
    assert faces is not None
    f = faces.astype(np.float64)
    return np.stack([0.5 * (f[:-1, :-1, 1:, 0] + f[:-1, :-1, :-1, 0]),
                     0.5 * (f[:-1, 1:, :-1, 1] + f[:-1, :-1, :-1, 1]),
                     0.5 * (f[1:, :-1, :-1, 2] + f[:-1, :-1, :-1, 2])], axis=-1)


def energy(fluid: Fluid3D, c: float, near: np.ndarray | None = None) -> float:
    """The wave's energy, ½ ∫ |u|² + P² / c², P the carried pressure after the last step, over `near` (all where
    None); L⁵/s²."""
    u = cell_velocity(fluid)
    p = scalar(fluid._carried)
    density = 0.5 * ((u * u).sum(axis=-1) + p * p / (c * c))
    sides = cell()
    return float((density[near] if near is not None else density).sum()) * sides[0] * sides[1] * sides[2]


def prime(fluid: Fluid3D, velocity, pressure: np.ndarray) -> None:
    """Start the wave from `velocity` on the faces and its pressure P (D, H, W, L²/s²): the carried pressures as steps
    of dt would have left them, P changing at −c² × the faces' divergence: P, P one step back, and Π, Π one step back,
    half a step and one and a half behind P (pressure_wave.py)."""
    set_faces(fluid, velocity)
    fluid._divergence_shader.use(fluid._faces.volume, fluid._obstacle, fluid._divergence_vol, fluid._cell,
                                 has_obstacles=False, closed=fluid._closed)
    c = fluid.settings.pressure.wave.speed
    change = -c * c * scalar(fluid._divergence_vol) * fluid.dt          # P's change over a step
    values = np.stack([pressure, pressure - change, pressure - 0.5 * change, pressure - 1.5 * change], axis=-1)
    glBindTexture(GL_TEXTURE_3D, fluid._carried.current.tex_id)
    glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, *GRID, GL_RGBA, GL_FLOAT, values.astype(np.float32))
    glBindTexture(GL_TEXTURE_3D, 0)
    fluid._dt_last = fluid.dt
    fluid._wave_running = True


def point_velocity(radius: float, flow: float = 0.0):
    """A push outward from the middle, 0.3 L/s at `radius`, a Gaussian, in a flow of `flow` L/s along x."""
    def velocity(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.sqrt(x * x + y * y + z * z) + 1e-9
        speed = 0.3 * (r / radius) * np.exp(0.5 - 0.5 * (r / radius) ** 2)
        return flow + speed * x / r, speed * y / r, speed * z / r
    return velocity


def ring(fluid: Fluid3D) -> tuple[float, float, float]:
    """The pressure ring's front along x, y and z from the middle, L: on each axis's line, out from the middle, the
    farthest peak of r |q| above 2% of its largest, the leading lobe; r because a spherical wave's pressure falls as
    1 / r, where the 2D's ring keeps more of its height."""
    q = np.abs(scalar(fluid._carried))
    x, y, z = centers()
    k, j, i = GRID[2] // 2, GRID[1] // 2, GRID[0] // 2
    fronts: list[float] = []
    for line, distance in ((q[k, j, :], x[k, j, :]), (q[k, :, i], y[k, :, i]), (q[:, j, i], z[:, j, i])):
        out = distance >= 0.0                                   # one half-line: the other mirrors it
        line, distance = line[out] * distance[out], distance[out]
        peaks = (line[1:-1] >= line[:-2]) & (line[1:-1] > line[2:]) & (line[1:-1] > 0.02 * line.max())
        fronts.append(float(distance[1:-1][peaks].max()) if peaks.any() else float('nan'))
    return fronts[0], fronts[1], fronts[2]


FRONT_STEPS: dict[float, tuple[int, int]] = {1.0: (9, 18), 10.0: (1, 3)}     # the two frames the front is read at
# The push's radius, L, as the 2D's. BDF2 damps the parts of the push a frame cannot show, so what is left runs at
# about c.
FRONT_SOURCE: dict[float, float] = {1.0: 0.03, 10.0: 0.08}


def front(c: float, overrides: list[str]) -> tuple[float, float, float]:
    """A point push's front, on x, y and z: how far it moves between the two frames of FRONT_STEPS, L."""
    fluid = fluid_at([*WAVE, f'pressure.wave.speed={c}', 'wall=CLOSED', *overrides])
    set_faces(fluid, point_velocity(FRONT_SOURCE[c]))
    first, second = FRONT_STEPS[c]
    radii: list[tuple[float, float, float]] = []
    for step in range(1, second + 1):
        fluid.update(1.0 / FPS)
        if step in (first, second):
            radii.append(ring(fluid))
    fluid.deallocate()
    return radii[1][0] - radii[0][0], radii[1][1] - radii[0][1], radii[1][2] - radii[0][2]


def carried_front(overrides: list[str]) -> tuple[float, float]:
    """A point push in a flow of 0.5 L/s along x, c 1 L/s, for 0.15 s: the ring's center's move along x, between its
    two crossings of the x axis, and the flow's own move, L."""
    fluid = fluid_at([*WAVE, 'pressure.wave.speed=1', 'wall=OPEN', *overrides])
    set_faces(fluid, point_velocity(0.03, 0.5))
    steps = 9
    for _ in range(steps):
        fluid.update(1.0 / FPS)
    q = np.abs(scalar(fluid._carried))
    u = cell_velocity(fluid)[..., 0]
    fluid.deallocate()
    x, y, z = centers()
    k, j = GRID[2] // 2, GRID[1] // 2
    line, across = q[k, j, :], x[k, j, :]
    shift = 0.5 * steps / FPS
    reach = 1.0 * steps / FPS + 0.06                    # the ring's radius at c 1 L/s, and its width
    left = across[np.argmax(line * (across < shift - 0.04) * (across > shift - reach))]
    right = across[np.argmax(line * (across > shift + 0.04) * (across < shift + reach))]
    flow = float(np.median(u[np.abs(y) > 0.3]))          # the flow away from the ring, as it is after the steps
    return float(0.5 * (left + right)), flow * steps / FPS


def plane_pulse(fluid: Fluid3D, angle: float, start: float) -> None:
    """A plane pulse in the x-y plane running along `angle` (radians from x), its middle at `start` L from the box's
    middle along it, a tenth of c at its peak, 0.03 L wide: u = f n, P = c f, so it runs one way only."""
    n = (np.cos(angle), np.sin(angle))
    peak = 0.1 * fluid.settings.pressure.wave.speed

    def profile(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return peak * np.exp(-0.5 * ((x * n[0] + y * n[1] - start) / 0.03) ** 2)

    def velocity(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = profile(x, y)
        return f * n[0], f * n[1], np.zeros_like(f)
    x, y, _ = centers()
    prime(fluid, velocity, fluid.settings.pressure.wave.speed * profile(x, y))


WALL_SPEED: float = 0.2     # L/s: the pulse, 0.03 L wide, lasts 9 frames, which BDF2 keeps


def wall_return(closed: bool, angle: float, overrides: list[str]) -> float:
    """A plane pulse at WALL_SPEED against the walls, after it has met them: the amplitude left, the square root of its
    energy over the start's. `angle` 0 straight on, along x, read in the band of y the disturbances of the walls it
    grazes have not reached; else that angle from x, read over all."""
    fluid = fluid_at([*WAVE, f'pressure.wave.speed={WALL_SPEED}', f'wall={"CLOSED" if closed else "OPEN"}',
                      *overrides], z_closed=True)
    half_x, half_y = box()[0] / 2.0, box()[1] / 2.0
    _, y, _ = centers()
    if angle == 0.0:
        start = half_x - 0.15
        seconds = 0.35                            # × 1 / c: met the wall 0.15 L on and, closed, back 0.2 L
        near = np.abs(y) < half_y - 0.45
    else:
        near = np.ones_like(y, dtype=bool)
        start = -0.1
        seconds = (half_x + half_y) / np.sqrt(2.0) + 0.25
    plane_pulse(fluid, angle, start)
    e0 = energy(fluid, WALL_SPEED, near)
    for _ in range(int(seconds / WALL_SPEED * FPS)):
        fluid.update(1.0 / FPS)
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


def ripple(length: float, overrides: list[str]) -> float:
    """A standing ripple `length` L long along x at low_flow's c, walls closed, 0.001 L/s so the water's own motion
    leaves it alone: its energy after 1 s over the start's."""
    fluid = fluid_at([*WAVE, f'pressure.wave.speed={RIPPLE_SPEED}', 'wall=CLOSED', *overrides])
    half_x = box()[0] / 2.0

    def velocity(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (0.001 * np.sin(2.0 * np.pi * x / length) * (np.abs(x) < half_x - 0.05), np.zeros_like(x),
                np.zeros_like(x))
    prime(fluid, velocity, np.zeros(GRID[::-1]))
    e0 = energy(fluid, RIPPLE_SPEED)
    for _ in range(int(FPS)):
        fluid.update(1.0 / FPS)
    e1 = energy(fluid, RIPPLE_SPEED)
    fluid.deallocate()
    return e1 / max(e0, 1e-30)


def fade(overrides: list[str]) -> float:
    """A point push at c 1 L/s, walls closed, after 1 s: the energy with `wave.fade_time` 0.5 s over without."""
    energies: list[float] = []
    for fade_time in (0.5, 0.0):
        fluid = fluid_at([*WAVE, 'pressure.wave.speed=1', f'pressure.wave.fade_time={fade_time}', 'wall=CLOSED',
                          *overrides])
        set_faces(fluid, point_velocity(0.03))
        for _ in range(int(FPS)):
            fluid.update(1.0 / FPS)
        energies.append(energy(fluid, 1.0))
        fluid.deallocate()
    return energies[0] / max(energies[1], 1e-30)


def changing_dt(overrides: list[str]) -> float:
    """A point push at WALL_SPEED, a tenth of it at 0.03 L, stepped 2.5 s at a dt changing frame to frame (1/60, 1/40 s
    in turn) against at a fixed 1/48 s: the energy's ratio, 1 without a kick."""
    results: list[float] = []
    for steps in ([1.0 / 60.0, 1.0 / 40.0] * 60, [1.0 / 48.0] * 120):
        fluid = fluid_at([*WAVE, f'pressure.wave.speed={WALL_SPEED}', 'wall=CLOSED', 'time.time_step=MEASURED',
                          'time.fps_smoothing=0', *overrides])
        push = point_velocity(0.03)

        def velocity(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            u, v, w = push(x, y, z)
            scale = 0.1 * WALL_SPEED / 0.3                  # point_velocity's 0.3 L/s to a tenth of the wave's speed
            return u * scale, v * scale, w * scale
        set_faces(fluid, velocity)
        for dt in steps:
            fluid.update(dt)
        results.append(energy(fluid, WALL_SPEED))
        fluid.deallocate()
    return results[0] / max(results[1], 1e-30)


def large_c(overrides: list[str]) -> float:
    """A smooth push along x, 0.3 L/s at its middle, 0.05 L wide, 5 steps, walls closed: the velocity at c 1000 L/s
    against the wave off, the largest difference over the largest speed."""
    velocities: list[np.ndarray] = []

    def velocity(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return 0.3 * np.exp(-0.5 * (x * x + y * y + z * z) / 0.05 ** 2), np.zeros_like(x), np.zeros_like(x)
    for wave in ([*WAVE, 'pressure.wave.speed=1000'], ['pressure.solver=MULTIGRID', 'pressure.reach=1']):
        fluid = fluid_at([*wave, 'wall=CLOSED', *overrides])
        set_faces(fluid, velocity)
        for _ in range(5):
            fluid.update(1.0 / FPS)
        velocities.append(cell_velocity(fluid))
        fluid.deallocate()
    return float(np.abs(velocities[0] - velocities[1]).max() / max(np.abs(velocities[1]).max(), 1e-12))


WAVE_CASES: tuple[str, ...] = ('front', 'carried', 'walls', 'ripple', 'fade', 'dt', 'large')


def wave_checks(results: mh.Results, overrides: list[str], cases: set[str]) -> None:
    """The pressure wave's cases named in `cases`."""
    for c in ((1.0, 10.0) if 'front' in cases else ()):
        moved = dict(zip('xyz', front(c, overrides)))
        expected = c * (FRONT_STEPS[c][1] - FRONT_STEPS[c][0]) / FPS
        print(f'front c {c:g}: x {moved["x"]:.4f} y {moved["y"]:.4f} z {moved["z"]:.4f} L, c t {expected:.4f}',
              flush=True)
        # at 10 L/s a frame moves the front 0.17 L: only the long axis holds two frames; its broad lobe, read as the
        # peak of r |P|, reads up to 0.15 off (the 2D's 0.05)
        for axis in ('xyz' if c < 5.0 else 'y'):
            results.check(f'front c {c:g} {axis}', abs(moved[axis] / expected - 1.0) <= (0.1 if c < 5.0 else 0.15),
                          f'{moved[axis] / expected:.3f} of c t')
    if 'carried' in cases:
        moved_by, expected_by = carried_front(overrides)
        print(f'carried: the ring moved {moved_by:.4f} L, {expected_by:.4f} expected', flush=True)
        results.check('carried with a flow', abs(moved_by / expected_by - 1.0) <= 0.2, f'{moved_by / expected_by:.3f} of U t')
    for closed in ((True, False) if 'walls' in cases else ()):
        for angle in (0.0, np.pi / 4.0):
            left = wall_return(closed, angle, overrides)
            wall = 'closed' if closed else 'open'
            print(f'{wall} wall at {np.degrees(angle):.0f}°: {left:.3f} of the amplitude left', flush=True)
            if closed:
                results.check(f'{wall} {np.degrees(angle):.0f}° reflects', left >= 0.8, f'{left:.3f}')
            elif angle == 0.0:
                results.check(f'{wall} 0° lets it out', left <= 0.05, f'{left:.3f}')
            else:
                results.check(f'{wall} 45° returns about 17%', left <= 0.3, f'{left:.3f}')
    for length in (RIPPLES if 'ripple' in cases else ()):
        kept, expected = ripple(length, overrides), bdf2_kept(RIPPLE_SPEED, length, 1.0)
        print(f'ripple {length:g} L at {RIPPLE_SPEED:g} L/s: energy kept {kept:.3f} over 1 s, BDF2 {expected:.3f}',
              flush=True)
        results.check(f'ripple {length:g} L as BDF2 keeps it', abs(kept - expected) <= 0.1,
                      f'{kept:.3f}, BDF2 {expected:.3f}')
    if 'fade' in cases:
        faded = fade(overrides)
        print(f'fade_time 0.5 s: energy after 1 s {faded:.5f} of without', flush=True)
        results.check('fade_time settles it', faded <= 0.01, f'{faded:.5f}')
    if 'dt' in cases:
        ratio = changing_dt(overrides)
        print(f'changing dt: energy {ratio:.3f} of the fixed step\'s', flush=True)
        results.check('changing dt, no kick', abs(ratio - 1.0) <= 0.05, f'{ratio:.3f}')
    if 'large' in cases:
        difference = large_c(overrides)
        print(f'c 1000, closed: velocity off today\'s by {difference:.5f} of its largest', flush=True)
        results.check('c very large, closed = today', difference <= 0.01, f'{difference:.5f}')


def main() -> int:
    assert __doc__ is not None
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--set', action='append', default=[])
    parser.add_argument('--wave', nargs='*', choices=WAVE_CASES, help='only these of the pressure wave\'s cases')
    args = parser.parse_args()
    window = mh.context()
    results = mh.Results(False)
    wave_checks(results, args.set, set(args.wave or WAVE_CASES))
    glfw.destroy_window(window)
    glfw.terminate()
    print(f"{len(results.failed)} failed: {', '.join(results.failed)}" if results.failed else 'all checks passed')
    return 1 if results.failed else 0


if __name__ == '__main__':
    sys.exit(main())
