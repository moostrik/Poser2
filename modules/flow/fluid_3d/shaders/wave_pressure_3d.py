"""WavePressure3D - the pressure wave's carried pressures after a step, from the solve's pressure (pressure_wave.py)."""
from __future__ import annotations

from OpenGL.GL import GL_RGBA32F, glUniform1f, glUseProgram

from modules.gl import Texture3D, ComputeShader
from ...pressure_wave import WaveStep
from .face_binding import bind_cells


class WavePressure3D(ComputeShader):
    """The carried pressures P, P_last, Π, Π_last after a BDF2 step, from the solve's M = dt Π."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, solved: Texture3D, carried: Texture3D, carried_out: Texture3D, wave: WaveStep) -> None:
        """The new carried pressures into `carried_out` (RGBA32F) from `solved`, M (R32F), and `carried`, the old as
        the solve took them (RGBA32F)."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        cells = (carried_out.width, carried_out.height, carried_out.depth)
        solved.bind(0)
        carried.bind(1)
        self.bind_image_write(0, carried_out, GL_RGBA32F)
        bind_cells(self, cells)
        glUniform1f(self.get_uniform_loc('uTimeStep'), wave.time_step)
        glUniform1f(self.get_uniform_loc('uLead'), wave.lead)
        glUniform1f(self.get_uniform_loc('uCarry'), wave.carry)
        self.dispatch(*cells)
