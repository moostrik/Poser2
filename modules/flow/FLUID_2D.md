# The 2D fluid

Every quantity and setting here is in a meaningful unit ([FLOW.md](FLOW.md#the-2d-and-3d-flow-systems)), every length in L ([FLOW.md](FLOW.md#the-domain-and-l)).

The 2D fluid is the 3D fluid on a plane: the same inputs, settings, names and laws for what a plane has, on its own
fragment shaders. What each law is, and why, is in [FLUID_3D.md](FLUID_3D.md); this document holds what the 2D does
differently. How the stages fit together is in [FLOW.md](FLOW.md), what is next in low_flow's plan
([LOW_FLOW_PLAN.md](../../apps/low_flow/LOW_FLOW_PLAN.md)). The fluid is `Fluid2D`
(`fluid_2d/fluid_2d.py`), its layer `Fluid2DLayer` (`modules/render/modules/flow/fluid_2d_layer.py`), run by
low_flow; hd_trio runs its own copy (`apps/hd_trio/flow/`).

## What it is

| Part         | The 2D                                                                                                            |
|--------------|-------------------------------------------------------------------------------------------------------------------|
| the grid     | `width` × `height` cells, each rounded up to a multiple of 8; 1080 × 1920 by default, half the 4K output each way |
| the velocity | at the cells' centers (RG16F), L/s, x right and y as the 3D's; no faces                                           |
| the density  | at the output's size, apart from the grid (RGBA16F, premultiplied), carried by the grid's velocity                |
| the cell     | in L: the domain's sides in L over `width` across and over `height` high                                          |
| the passes   | each a fragment shader; the pressure's solvers and the viscosity's compute shaders                                |

A step runs in the 3D's order ([FLUID_3D.md](FLUID_3D.md#the-fluid)): the velocity carried along itself, its
viscosity, its confinement, the buoyancy, the projection with the expansion, then the temperature and the density
carried by the projected velocity. The inputs come before the step, as the 3D takes them
([FLUID_3D.md](FLUID_3D.md#the-inputs)), each its own 2D fragment shader (`InjectVelocity2D`, `InjectDensity2D`,
`InjectScalar2D`).

## The settings

The panel is the 3D's for what a plane has: each setting sits at the 3D's path, under its name, in its unit and with
its default, the sizes apart (`modules/flow/tests/test_fluid_2d_settings.py`). What the 2D has of each group:

| Group         | The 2D's settings                                                                              | The 3D's law                                                                                     |
|---------------|------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| root          | `guard`, `wall`, `slip_time`, `width`, `height`                                                | [the guard](FLUID_3D.md#the-guard), [the walls](FLUID_3D.md#the-walls)                           |
| `time`        | `time_step`, `fixed_fps`, `fps_smoothing`, `time_scale`                                        | every pass and input steps by the fluid's time                                                   |
| `gravity`     | `x`, `y`: gravity's direction, which the sink and the lift act along                           | [the buoyancy](FLUID_3D.md#the-buoyancy)                                                         |
| `input`       | the drags, the gains, the density's blend and release                                          | [the inputs](FLUID_3D.md#the-inputs)                                                             |
| `velocity`    | `advection`, `limiter`, `advection_scale`, `fade_time`, `evaporation_time`, `evaporation_knee` | [the advection](FLUID_3D.md#the-advection), [the fade](FLUID_3D.md#the-fade-and-the-evaporation) |
| `viscosity`   | `enabled`, `viscosity` (L²/s), `iterations`                                                    | implicit diffusion, Jacobi                                                                       |
| `vorticity`   | `enabled`, `strength_1` to `_3`, `radius_1` to `_3` (L)                                        | the force ε h (N × ω) dt, h the cell's width (Fedkiw 2001)                                       |
| `temperature` | `enabled`, `buoyancy`, `fade_time`, `evaporation_time`, `evaporation_knee`                     | [the buoyancy](FLUID_3D.md#the-buoyancy)                                                         |
| `expansion`   | `enabled`, `rate`                                                                              | [the expansion](FLUID_3D.md#the-expansion)                                                       |
| `pressure`    | `enabled`, `solver`, `reach`; `jacobi`, `sor`, `multigrid`: each solver's own group            | [the pressure](FLUID_3D.md#the-pressure)                                                         |
| `wave`        | in `pressure`: `enabled`, `speed` (L/s), `fade_time` (s)                                       | the 2D's own: the pressure wave (below)                                                          |
| `density`     | `color_space`, `sink`, `advection`, `limiter`, `advection_scale`, `fade_time`, the evaporation | [the density's blend](FLUID_3D.md#the-densitys-blend), the buoyancy                              |

The `pressure.wave` group is the 2D's own, with no 3D path yet: the test names it (`OWN_SETTINGS`) and holds it to
neither the 3D's units nor its defaults.

low_flow's settings file holds every key of these settings and loads into them (`apps/low_flow/tests/test_fluid_settings_file.py`);
its values are its own look. deep_flow's gravity points along z, so on the plane the default points down the screen
at its length, (0, −0.02).

## What it does differently

- The walls are the 3D's ([FLUID_3D.md](FLUID_3D.md#the-walls)), written once (`walls_2d.glsl`) and read by every
  pass that reads a neighbor beyond the field: the divergence, the gradient, every pressure solver and multigrid
  level, the curl and the viscosity. Beyond a closed wall the velocity's component through it is turned and along
  it (2k − 1) of it, the pressure the cell's own; beyond an open wall the velocity the same, the pressure its
  negative, 0 on the wall's face, or with the pressure wave the absorbing wall (below). The velocity sits at the cells' centers, so the wall's face is the mean of the
  edge cell and its ghost: closed, nothing through it. A trace that reads beyond a wall reads the field's
  texture: closed, the edge cell; open, still water, 0. The density and the temperature are read the same way.
- A closed wall slips as the 3D's: k = 0.01^(dt / `slip_time`), the velocity along the wall of the cells against
  it multiplied by k in the advection, 1 free-slip.

  Checked in the GPU harness, 2026-11-19, low_flow plan D5, at 64 × 64: a flow along a closed wall shows
  no curl at it and the viscosity takes nothing; at `slip_time` 2 the wall's cells keep 0.4773 of 0.5, the
  law's 0.4775, the inside 0.5; a flow of 1 L/s into the walls, projected, keeps a mean of 0.016 closed and
  1.000 open.
- The confinements are the 3D's three ([FLUID_3D.md](FLUID_3D.md#the-fluid), its passes), each
  its strength and its radius in L, each running while its strength is above 0. On the plane the curl is a
  scalar, ω along z, so the three fit one texture, a channel each: `VorticityCurl` writes them in one pass,
  `VorticityForce` sums their forces ε h (N × ω) dt, N × ω = (N.y ω, −N.x ω), in one, added to the velocity once.
  Beyond the walls the curl's magnitude is the edge cell's, as the 3D's ghost: no slope toward a wall for the
  force to push along.

  Checked in the GPU harness, 2026-11-19, low_flow plan D6, at 128 × 128: a rigid rotation's curl is 2Ω in
  each channel at radii of 2, 5 and 9 cells; on a vortex, confinement 2 alone gives confinement 1's force to the
  bit, two alike twice it.
- The solvers are the 3D's on the plane, each its own 2D kernel ([FLUID_3D.md](FLUID_3D.md#the-pressure)):
  `JACOBI` five iterations a dispatch in shared memory (`JacobiPressureCompute`), `SOR` red-black over-relaxed
  (`SorPressure2D`), `MULTIGRID` V-cycles (`MultigridPressure2D`: `SorPressure2D` at omega 1 smoothing,
  `ResidualRestrict2D`, `Prolong2D`, the coarsest level in one workgroup by `CoarsePressure2D`), the pressure in R32F.
  At 1080 × 1920 the multigrid has 7 levels below the finest. A coarse cell is two fine cells from 0 along an axis
  the level halves; where the fine level is odd the last has one, its missing fine cell a residual of 0. The
  restriction so keeps the residual's sum: with every wall closed the coarse right-hand side sums to 0 as the fine
  one does. Averaged over the fine cells there only, the edge cells counted double, a coarse level's sum was not 0,
  the coarsest level's sweeps grew the pressure's constant step after step and the closed walls blew up (JACOBI stayed
  calm) **(deduction)**. The prolongation reads the coarse level stretched over the fine (the sizes' ratio), so the
  coarse walls lie on the fine walls: read at half the fine position, an odd level's 0 of an open wall lay past the
  real wall, and the water drifted away from it with noise at that wall **(deduction)**.

  Measured in the GPU harness, 2026-11-19, low_flow plan D3, at reach 1, a result: one centered velocity (three
  swirling sources, 0 at the walls) projected once from a pressure of 0 at 270 × 480, the residual |div − L p| over
  |div| by `ResidualRestrict2D` at (1, 1), its low frequencies the residual's 8 × 8 means, and the divergence after by
  the fluid's own pass; one run, closed walls (open alike, the multigrid's a little lower):

  | Solver           | Residual | Low frequencies | Divergence after |
  |------------------|----------|-----------------|------------------|
  | Jacobi 40        | 0.966    | 0.972           | 0.959            |
  | Gauss–Seidel 40  | 0.918    | 0.926           | 0.911            |
  | SOR 40, 1.8      | 4.875    | 0.534           | 0.522            |
  | multigrid, 1     | 0.093    | 0.094           | 0.093            |
  | multigrid, 2     | 0.015    | 0.016           | 0.017            |
  | multigrid, 4     | 0.0008   | 0.0007          | 0.0047           |

  From rest the error is the swirls' size, which Jacobi and Gauss–Seidel barely reach in 40 sweeps; SOR's
  over-relaxation reaches it and leaves the high frequencies worse **(deduction)**. Each V-cycle divides the
  residual by six or more.
- The reach is the 3D's ([FLUID_3D.md](FLUID_3D.md#the-pressure)), L the field's longest side (the larger of its
  width and height): `pressure.reach` under 1, every solver solves
  (∇² − 1/reach²) p = div, and a point source's pressure falls off as K₀(r/reach)/(2π) on the plane.

  Measured in the GPU harness, 2026-11-19, low_flow plan G2, a result: 512 × 512, the walls closed, a point source
  at the middle, a reach of 0.05 L; one run each:

  | Measure                                                          | Multigrid, 30 cycles    | SOR 1.8, 1500 sweeps | Jacobi, 40000 |
  |------------------------------------------------------------------|-------------------------|----------------------|---------------|
  | the pressure against K₀(r/reach)/(2π), 4 cells to 4 reaches      | 0.3% at most, 0.0% mean | the same             | the same      |
  | everywhere: a dipole's pressure, against the solvers before G2   | the same to the bit     | the same             | the same      |

  The source alone, its sum not 0, the multigrid cycled on: the pressure's mean

  | Reach        | After 10 cycles | After 40 cycles |
  |--------------|-----------------|-----------------|
  | everywhere   | −1.7e-5         | −6.7e-5         |
  | 0.05 L  | −9.5e-9         | −9.5e-9         |

  Jacobi takes about (reach / cell)² iterations to reach the falloff: at 4000 (25.6 cells a reach) it was 39% off on
  average.
- The pressure wave (`pressure.wave`, off by default) makes a push travel instead of reaching the whole field at
  once: artificial compressibility (Chorin 1967), the low-Mach pressure of a compressible fluid, ∂P/∂t + u·∇P =
  −c² ∇·u − P/τ, c `wave.speed` and τ = `wave.fade_time` / ln 100. A push runs outward as a front at c, carried a
  little by the water, and the water can overshoot and swing back. It is stepped by Crank–Nicolson, which holds at
  every speed with no sub-steps and keeps a wave's energy where backward Euler would damp every ripple shorter than
  about 2π c dt; an explicit step would hold only below 0.056 L/s at 60 fps and 1080 wide. Its speed is
  atan(ck dt/2)/(ck dt/2) of c at wavenumber k, so a front of a few cells at 10 L/s runs slower than c.

  In the code's pressure q = dt × P the gradient subtracts the Crank–Nicolson mean m = dt (P_old + P_new) / 2,
  found by the screened solve ∇²m − (1 + dt/(2τ)) m / (c dt / 2)² = ∇·u* + D_old − q_old / (c dt / 2)²: the wave's
  term sits on the diagonal beside the reach's screening (`_wave_diagonal`), so every solver and multigrid level
  takes it. q_old is the carried pressure (`_carried_fbo`, R32F): advected by the velocity and rescaled by
  dt / dt_last each step (`_carry_wave_pressure`), then 2m − q_old (`WavePressure2D`, in `_end_wave_step`). D_old is
  the divergence of the projected velocity, measured after the projection (`_divergence_old_fbo`), not advected: an
  advected divergence drifts from its zero mean. The divergence target is R32F while the wave is on. As c grows the
  wave term goes to 0 and the solve is the incompressible one; with `pressure.enabled` off, or reach 0, there is no
  wave either. The wave off, no pass of it runs.

  A closed wall reflects a front. An open wall absorbs it: the textbook's absorbing wall (Engquist and Majda 1977,
  first order, ∂P/∂t + c ∂P/∂n = 0 on the face) in `walls_2d.glsl`'s `wall_pressure`, its factor from c dt / 2 and
  the cell size across that wall at each multigrid level, its known part, the old carried pressure, read at the
  edge cells in the right-hand side and the gradient. A front arriving straight on leaves; one at θ comes back by
  (1 − cos θ) / (1 + cos θ), 17% at 45°, which `wave.fade_time` damps. At a large c the open wall tends to
  ∂P/∂n = 0, not the pressure 0 it has without the wave, so a slow flow through it is not held back.

  Checked in the GPU harness (`scripts/fluid_2d_check.py --wave`), 2026-12-06, a result: low_flow's 1080 × 1920
  grid, portrait and landscape, multigrid at 4 cycles, reach 1; one run each:

  | Case                                                          | Result                               |
  |---------------------------------------------------------------|--------------------------------------|
  | a point push's front at c 1 L/s, of c t                       | 0.988                                |
  | the front at c 10 L/s, of c t                                 | 0.828, Crank–Nicolson's speed 0.774  |
  | the front carried by a flow, of U t                           | 0.90                                 |
  | a closed wall, the amplitude back, straight on / at 45°       | 1.03 / 1.10                          |
  | an open wall, the amplitude back, straight on / at 45°        | 0.012 / 0.171                        |
  | a ripple of 0.1 L at 10 L/s, energy kept over 1 s, por./land. | 0.82 / 0.85                          |
  | `fade_time` 0.5 s, the energy after 1 s against 0             | 0.00038                              |
  | dt changing frame to frame, the energy against a fixed dt     | 1.013                                |
  | c 1000, closed, velocity off the solve without, por./land.    | 0.002 / 0.003                        |

  At 1 cycle the energy grows on the harness, and at 2 the portrait's ripple grows 170 times; in low_flow 1 and 4
  look alike **(site fact)**. A closed wall gives back slightly more than it takes **(deduction: the central
  divergence and gradient make a wider Laplacian than the compact one the solve inverts)**.
- MacCormack is the 3D's on the plane, its own kernel (`MacCormack2D`, [FLUID_3D.md](FLUID_3D.md#the-advection)):
  the plain step into a predictor per field (`_velocity_scratch`, `_temperature_scratch`, `_density_scratch`, each
  allocated at its field's first MacCormack step at its size), then half its error traced forward added back,
  limited by the source's four texels around the backward trace. The temperature takes the density's `advection`
  and `limiter`.

  Measured in the GPU harness, 2026-11-19, low_flow plan D4, a result: a 128 × 128 grid under a 256 × 256
  density, 50 steps of 0.02 s; one run each:

  | Measure                                                     | Semi-Lagrangian | MacCormack, clamp | MacCormack, revert |
  |-------------------------------------------------------------|-----------------|-------------------|--------------------|
  | a square at (0.3, 0.2) L/s: its edge, 99.5% gradient   | 0.153           | 0.184             | 0.184              |
  | a swirl carried and projected: its mean speed, of its start | 0.947           |                   | 0.977              |

- The expansion is the 3D's ([FLUID_3D.md](FLUID_3D.md#the-expansion)): with every wall closed, at reach 1, its mean
  over the water's cells comes off first, summed by `ExpansionMean2D` as `ExpansionMean3D` sums it (per workgroup
  into a buffer, then one group over the partials, a float, nothing read back; the obstacles' cells left out). A mip
  chain's top level is no mean at a size that is not a power of two.

  Measured in the GPU harness, 2026-11-19, low_flow plan G1, a result: 1080 × 1920, the walls closed, the water at
  rest, a disc of full presence 0.15 L in radius off the middle, rate 0.5/s, one projection; one run:

  | Measure                                          | Value                  |
  |--------------------------------------------------|------------------------|
  | the mean by `ExpansionMean2D`, of numpy's        | 4.9e-8 off             |
  | the top mip level (before G1), of numpy's        | 4.5e-4 off             |
  | the divergence's target: its mean, of the source | −2.8e-6 against 2.0e-2 |

  The target's mean is within its half float's rounding (2.3e-4 at its largest cell).
- The guard counts the velocity, the density and the temperature in the advection, the one pass that writes each.
- One GPU timer, `GPU fluid`, holds the step; the layer's `GPU fluid inject` the inputs.
