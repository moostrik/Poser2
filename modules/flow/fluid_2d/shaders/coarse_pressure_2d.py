"""CoarsePressure2D - the 2D multigrid's coarsest level solved in one dispatch."""
from __future__ import annotations

from OpenGL.GL import GL_R32F, glDispatchCompute, glUniform1f, glUniform1i, glUniform2f, glUniform2i, glUseProgram

from modules.gl import Texture, ComputeShader


class CoarsePressure2D(ComputeShader):
    """Red-black Gauss–Seidel sweeps of a level of at most `MAX_CELLS` cells by one workgroup in shared memory."""

    MAX_CELLS: int = 4096       # coarse_pressure_2d.comp's MAX_CELLS: two floats a cell, 32 KB of shared memory

    def fits(self, pressure: Texture) -> bool:
        return pressure.width * pressure.height <= self.MAX_CELLS

    def solve(self, pressure: Texture, divergence: Texture, cell: tuple[float, float], sweeps: int, closed: bool,
              screening: float = 0.0, wave_step: float = 0.0) -> None:
        """`sweeps` red-black sweeps on `pressure` in place (R32F), `divergence` its right-hand side; `wave_step` the
        pressure wave's c dt / 2 (L) at an open wall, 0 none."""
        if not self.allocated or not self.shader_program:
            return
        alpha = (1.0 / (cell[0] * cell[0]), 1.0 / (cell[1] * cell[1]))
        glUseProgram(self.shader_program)
        divergence.bind(0)
        self.bind_image_readwrite(0, pressure, GL_R32F)
        glUniform2f(self.get_uniform_loc("uAlpha"), *alpha)
        glUniform1f(self.get_uniform_loc("uBeta"), 1.0 / (2.0 * sum(alpha) + screening))
        glUniform1i(self.get_uniform_loc("uSweeps"), sweeps)
        glUniform2i(self.get_uniform_loc("uSize"), pressure.width, pressure.height)
        glUniform1i(self.get_uniform_loc("uClosed"), int(closed))
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave_step)
        glDispatchCompute(1, 1, 1)
