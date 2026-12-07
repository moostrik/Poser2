"""The pressure wave's step, shared by the 2D and the 3D fluid: BDF2 (the second-order backward difference), variable
step. How and why: FLUID_3D.md's "The pressure wave".

The carried pressures, four channels carried along with the water: P (the pressure after the last step), P of the step
before, Π (the pressure the last step's gradient took) and Π of the step before; all in L²/s². The solve finds this
step's Π × dt; the gradient subtracts it, and P follows from it (`WaveStep.lead`, `WaveStep.carry`)."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WaveStep:
    """One step's weights.
        wall_step     c dt / a (L): the open wall's absorbing step at a cell side h is wall_step / h (walls)
        diagonal      the solve's term beside the screening, (a + dt/τ) a / (c dt)², 1/L²
        rhs_weights   on the carried pressures, taken off the right-hand side: (b, −c, (a + dt/τ) c/ω, 0) / (dt c²)
        wall_weights  on the carried pressures, the open wall's old face values: (0, 0, b, −c) dt / a
        lead          a: P = a Π − carry × Π_last
        carry         c / ω
        time_step     dt (s)
    a, b, c are BDF2's weights at the step ratio ω = dt / dt_last: (1 + 2ω) / (1 + ω), 1 + ω, ω² / (1 + ω); 3/2, 2,
    1/2 at an even step. τ = fade_time / ln 100."""
    wall_step: float
    diagonal: float
    rhs_weights: tuple[float, float, float, float]
    wall_weights: tuple[float, float, float, float]
    lead: float
    carry: float
    time_step: float


def wave_step(dt: float, dt_last: float, speed: float, fade_time: float) -> WaveStep:
    """The weights for a step of `dt` after one of `dt_last` (s), the wave at `speed` (L/s), fading to 1% over
    `fade_time` seconds (0 never)."""
    ratio: float = dt / dt_last if dt_last > 0.0 else 1.0
    lead: float = (1.0 + 2.0 * ratio) / (1.0 + ratio)
    last: float = 1.0 + ratio
    before: float = ratio * ratio / (1.0 + ratio)
    fade: float = dt * math.log(100.0) / fade_time if fade_time > 0.0 else 0.0       # dt / τ
    reach: float = speed * dt
    rhs: float = 1.0 / (dt * speed * speed)
    return WaveStep(
        wall_step=reach / lead,
        diagonal=(lead + fade) * lead / (reach * reach),
        rhs_weights=(last * rhs, -before * rhs, (lead + fade) * before / ratio * rhs, 0.0),
        wall_weights=(0.0, 0.0, last * dt / lead, -before * dt / lead),
        lead=lead,
        carry=before / ratio,
        time_step=dt)
