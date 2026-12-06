"""WavePressure2D - the pressure wave's carried pressure after a step: 2m − q_old, from the solve's mean m."""

from OpenGL.GL import glUseProgram
from modules.gl import Shader, draw_quad, Texture


class WavePressure2D(Shader):
    """The carried pressure q_new = 2m − q_old (Crank–Nicolson: m the mean of q_old and q_new), in the code's
    pressure q = dt × P."""

    def use(self, mean: Texture, carried: Texture) -> None:
        """Draw q_new from `mean`, the solve's m (R32F), and `carried`, q_old as the solve took it (R32F)."""
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        mean.bind(0)
        carried.bind(1)
        draw_quad()
