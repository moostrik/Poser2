"""Prolong3D - the coarser level's correction added to a level, for the multigrid."""
from __future__ import annotations

from OpenGL.GL import GL_R32F, glUniform3i, glUseProgram

from modules.gl import Texture3D, ComputeShader
from .face_binding import bind_wave


class Prolong3D(ComputeShader):
    """fine += the coarse correction, trilinear at the fine cell's center, beyond the box the walls' ghost."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, coarse: Texture3D, fine: Texture3D, coarse_cell: tuple[float, float, float],
            closed: tuple[bool, bool, bool] = (True, True, True), wave_step: float = 0.0) -> None:
        """fine += the correction `coarse`, whose cell is `coarse_cell` (L); `wave_step` the pressure wave's c dt / 2
        (L) at an open wall, 0 none."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        self.bind_image_read(1, coarse, GL_R32F)
        self.bind_image_readwrite(0, fine, GL_R32F)
        glUniform3i(self.get_uniform_loc("uFineSize"), fine.width, fine.height, fine.depth)
        glUniform3i(self.get_uniform_loc("uCoarseSize"), coarse.width, coarse.height, coarse.depth)
        glUniform3i(self.get_uniform_loc("uClosed"), *(int(c) for c in closed))
        bind_wave(self, wave_step, coarse_cell)
        self.dispatch(fine.width, fine.height, fine.depth)
