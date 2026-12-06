"""ResidualRestrict2D - the 2D multigrid's residual restricted to the next coarser level in one pass."""
from __future__ import annotations

from OpenGL.GL import GL_R32F, glUniform1f, glUniform1i, glUniform2f, glUniform2i, glUseProgram

from modules.gl import Texture, ComputeShader


class ResidualRestrict2D(ComputeShader):
    """Each coarse cell the mean of its fine cells' residuals (past an odd level's edge 0), div - L p, worked out where they are read."""

    WORKGROUP_SIZE_X = 16
    WORKGROUP_SIZE_Y = 16
    WORKGROUP_SIZE_Z = 1

    def use(self, pressure: Texture, divergence: Texture, obstacle: Texture, coarse: Texture, cell: tuple[float, float],
            factor: tuple[int, int], has_obstacles: bool, closed: bool, screening: float = 0.0,
            wave_step: float = 0.0) -> None:
        """The fine level's (`pressure`, `divergence`, `cell`) residual restricted into `coarse` (R32F); `wave_step`
        the pressure wave's c dt / 2 (L) at an open wall, 0 none."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        divergence.bind(0)
        obstacle.bind(1)
        self.bind_image_read(0, pressure, GL_R32F)
        self.bind_image_write(1, coarse, GL_R32F)
        glUniform2f(self.get_uniform_loc("uAlpha"), 1.0 / (cell[0] * cell[0]), 1.0 / (cell[1] * cell[1]))
        glUniform2i(self.get_uniform_loc("uFactor"), *factor)
        glUniform1f(self.get_uniform_loc("uScreening"), screening)
        glUniform2i(self.get_uniform_loc("uSize"), pressure.width, pressure.height)
        glUniform2i(self.get_uniform_loc("uCoarseSize"), coarse.width, coarse.height)
        glUniform1i(self.get_uniform_loc("uHasObstacles"), int(has_obstacles))
        glUniform1i(self.get_uniform_loc("uClosed"), int(closed))
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave_step)
        self.dispatch(coarse.width, coarse.height)
