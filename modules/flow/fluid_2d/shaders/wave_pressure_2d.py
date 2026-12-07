"""WavePressure2D - the pressure wave's carried pressures after a step, from the solve's pressure (pressure_wave.py)."""

from OpenGL.GL import glUniform1f, glUseProgram
from modules.gl import Shader, draw_quad, Texture
from ...pressure_wave import WaveStep


class WavePressure2D(Shader):
    """The carried pressures P, P_last, Π, Π_last after a BDF2 step, from the solve's M = dt Π."""

    def use(self, solved: Texture, carried: Texture, wave: WaveStep) -> None:
        """Draw the new carried pressures from `solved`, M (R32F), and `carried`, the old as the solve took them
        (RGBA32F)."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        solved.bind(0)
        carried.bind(1)
        glUniform1f(self.get_uniform_loc("uTimeStep"), wave.time_step)
        glUniform1f(self.get_uniform_loc("uLead"), wave.lead)
        glUniform1f(self.get_uniform_loc("uCarry"), wave.carry)
        draw_quad()
