"""Prolong2D - the coarser level's correction added to a level, for the 2D multigrid."""
from __future__ import annotations

from OpenGL.GL import GL_R32F, glUniform1f, glUniform1i, glUniform2f, glUniform2i, glUseProgram

from modules.gl import Texture, ComputeShader


class Prolong2D(ComputeShader):
    """fine += the coarse correction, bilinear at the fine cell's center, beyond the field the walls' ghost."""

    WORKGROUP_SIZE_X = 16
    WORKGROUP_SIZE_Y = 16
    WORKGROUP_SIZE_Z = 1

    def use(self, coarse: Texture, fine: Texture, coarse_cell: tuple[float, float], closed: bool = True,
            wave_step: float = 0.0) -> None:
        """fine += the correction `coarse`, whose cell is `coarse_cell` (L); `wave_step` the pressure wave's c dt / 2
        (L) at an open wall, 0 none."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        self.bind_image_read(1, coarse, GL_R32F)
        self.bind_image_readwrite(0, fine, GL_R32F)
        glUniform2i(self.get_uniform_loc("uFineSize"), fine.width, fine.height)
        glUniform2i(self.get_uniform_loc("uCoarseSize"), coarse.width, coarse.height)
        glUniform2f(self.get_uniform_loc("uCoarseCell"), *coarse_cell)
        glUniform1i(self.get_uniform_loc("uClosed"), int(closed))
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave_step)
        self.dispatch(fine.width, fine.height)
