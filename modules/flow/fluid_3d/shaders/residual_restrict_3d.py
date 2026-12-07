"""ResidualRestrict3D - the multigrid's residual restricted to the next coarser level in one pass."""
from __future__ import annotations

from OpenGL.GL import GL_R32F, glUniform1f, glUniform1i, glUniform3f, glUniform3i, glUseProgram

from modules.gl import Texture3D, ComputeShader
from .face_binding import bind_wave


class ResidualRestrict3D(ComputeShader):
    """Each coarse cell the mean of its fine cells' residuals (past an odd level's edge 0), div - L p, worked out where they are read."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, pressure: Texture3D, divergence: Texture3D, obstacle: Texture3D, coarse: Texture3D, cell: tuple[float, float, float], factor: tuple[int, int, int],
            has_obstacles: bool, closed: tuple[bool, bool, bool], screening: float = 0.0, wave_step: float = 0.0) -> None:
        """The fine level's (`pressure`, `divergence`, `cell`) residual restricted into `coarse` (R32F); `wave_step`
        the pressure wave's c dt / a (L) at an open wall, 0 none."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        divergence.bind(0)
        obstacle.bind(1)
        self.bind_image_read(0, pressure, GL_R32F)
        self.bind_image_write(1, coarse, GL_R32F)
        glUniform3f(self.get_uniform_loc("uAlpha"), *(1.0 / (cell[0] * cell[0]), 1.0 / (cell[1] * cell[1]), 1.0 / (cell[2] * cell[2])))
        glUniform3i(self.get_uniform_loc("uFactor"), *factor)
        glUniform1f(self.get_uniform_loc("uScreening"), screening)
        glUniform3i(self.get_uniform_loc("uSize"), pressure.width, pressure.height, pressure.depth)
        glUniform3i(self.get_uniform_loc("uCoarseSize"), coarse.width, coarse.height, coarse.depth)
        glUniform1i(self.get_uniform_loc("uHasObstacles"), int(has_obstacles))
        glUniform3i(self.get_uniform_loc("uClosed"), *(int(c) for c in closed))
        bind_wave(self, wave_step, cell)
        self.dispatch(coarse.width, coarse.height, coarse.depth)
