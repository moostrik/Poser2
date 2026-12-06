"""JacobiPressure3D - 3D Jacobi pressure solver with shared memory tiling."""
from __future__ import annotations

import math

from OpenGL.GL import GL_R32F, GL_READ_ONLY, GL_WRITE_ONLY, glUniform1f, glUniform1i, glUniform3f, glUniform3i, glUseProgram

from modules.gl import Texture3D, ComputeShader
from .face_binding import bind_wave


class JacobiPressure3D(ComputeShader):
    """3D Jacobi pressure solver with shared memory tiling in XYZ.

    Multi-iteration per dispatch. Workgroup processes a 16×16×2 tile with
    Z-halo layers in shared memory, eliminating per-iteration global reads
    for interior Z-neighbor pairs.
    """

    WORKGROUP_SIZE_X = 16
    WORKGROUP_SIZE_Y = 16
    WORKGROUP_SIZE_Z = 2

    DEFAULT_ITERATIONS_PER_DISPATCH = 5

    def __init__(self) -> None:
        super().__init__()

    def use(self, pressure_in: Texture3D, pressure_out: Texture3D,
            divergence: Texture3D, obstacle: Texture3D,
            cell: tuple[float, float, float],
            iterations: int = DEFAULT_ITERATIONS_PER_DISPATCH,
            has_obstacles: bool = True, closed: tuple[bool, bool, bool] = (True, True, True),
            screening: float = 0.0, wave_step: float = 0.0) -> None:
        """Run multiple 3D Jacobi pressure iterations.

        Args:
            pressure_in: Input pressure volume (R16F) — read via image
            pressure_out: Output pressure volume (R16F) — write via image
            divergence: Velocity divergence volume (R16F) — read via sampler
            obstacle: 3D obstacle mask (R8) — read via sampler
            cell: A cell's sides in L, x, y and z
            iterations: Number of iterations per dispatch
            has_obstacles: Whether obstacle logic is active
            screening: The screened equation's 1/reach² and the pressure wave's term (1/L²), on the diagonal; 0 none
            wave_step: The pressure wave's c dt / 2 (L) at an open wall (walls.glsl); 0 none
        """
        if not self.allocated or not self.shader_program:
            return

        dx, dy, dz = cell

        alpha_x = 1.0 / (dx * dx)
        alpha_y = 1.0 / (dy * dy)
        alpha_z = 1.0 / (dz * dz)
        beta = 1.0 / (2.0 * alpha_x + 2.0 * alpha_y + 2.0 * alpha_z + screening)

        glUseProgram(self.shader_program)

        # Samplers
        divergence.bind(0)
        obstacle.bind(1)

        # Images
        self.bind_image(0, pressure_in, GL_READ_ONLY, GL_R32F)
        self.bind_image(1, pressure_out, GL_WRITE_ONLY, GL_R32F)

        # Uniforms
        glUniform3f(self.get_uniform_loc("uAlpha"), alpha_x, alpha_y, alpha_z)
        glUniform1f(self.get_uniform_loc("uBeta"), beta)
        glUniform1i(self.get_uniform_loc("uIterations"), iterations)
        glUniform3i(self.get_uniform_loc("uSize"),
                    pressure_in.width, pressure_in.height, pressure_in.depth)
        glUniform1i(self.get_uniform_loc("uHasObstacles"), int(has_obstacles))
        glUniform3i(self.get_uniform_loc("uClosed"), *(int(c) for c in closed))
        bind_wave(self, wave_step, cell)

        self.dispatch(pressure_in.width, pressure_in.height, pressure_in.depth)

    def solve(self, pressure_a: Texture3D, pressure_b: Texture3D,
              divergence: Texture3D, obstacle: Texture3D,
              cell: tuple[float, float, float],
              total_iterations: int = 40,
              iterations_per_dispatch: int = DEFAULT_ITERATIONS_PER_DISPATCH,
              has_obstacles: bool = True, closed: tuple[bool, bool, bool] = (True, True, True),
              screening: float = 0.0, wave_step: float = 0.0) -> Texture3D:
        """Full pressure solve with automatic ping-pong.

        Args:
            pressure_a, pressure_b: Ping-pong pressure buffers
            divergence: Velocity divergence volume
            obstacle: 3D obstacle mask
            cell: A cell's sides in L, x, y and z
            total_iterations: Total Jacobi iterations
            iterations_per_dispatch: Iterations per compute dispatch
            has_obstacles: Whether obstacle logic is active

        Returns:
            The Texture3D containing the final pressure result
        """
        num_dispatches = math.ceil(total_iterations / iterations_per_dispatch)

        src = pressure_a
        dst = pressure_b

        for i in range(num_dispatches):
            iters = min(iterations_per_dispatch,
                        total_iterations - i * iterations_per_dispatch)
            self.use(src, dst, divergence, obstacle,
                     cell, iters,
                     has_obstacles, closed, screening, wave_step)
            src, dst = dst, src

        return pressure_a if (num_dispatches % 2 == 0) else pressure_b
