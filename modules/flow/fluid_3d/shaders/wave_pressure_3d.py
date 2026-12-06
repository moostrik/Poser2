"""WavePressure3D - the pressure wave's carried pressure after a step: 2m − q_old, from the solve's mean m."""
from __future__ import annotations

from OpenGL.GL import GL_R32F, glUseProgram

from modules.gl import Texture3D, ComputeShader
from .face_binding import bind_cells


class WavePressure3D(ComputeShader):
    """The carried pressure q_new = 2m − q_old (Crank–Nicolson: m the mean of q_old and q_new), in the code's
    pressure q = dt × P."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, mean: Texture3D, carried: Texture3D, carried_out: Texture3D) -> None:
        """q_new into `carried_out` (R32F) from `mean`, the solve's m (R32F), and `carried`, q_old as the solve took
        it (R32F)."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        cells = (carried_out.width, carried_out.height, carried_out.depth)
        mean.bind(0)
        carried.bind(1)
        self.bind_image_write(0, carried_out, GL_R32F)
        bind_cells(self, cells)
        self.dispatch(*cells)
