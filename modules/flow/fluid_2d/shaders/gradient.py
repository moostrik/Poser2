"""Gradient shader - Subtract pressure gradient from velocity."""

from OpenGL.GL import glUniform1f, glUniform1i, glUniform2f, glUseProgram
from modules.gl import Shader, draw_quad, Texture

import logging
logger = logging.getLogger(__name__)


class Gradient(Shader):
    """Subtract pressure gradient from velocity (projection step)."""

    def __init__(self) -> None:
        super().__init__()

    def use(self, velocity: Texture, pressure: Texture, obstacle: Texture, cell: tuple[float, float],
            has_obstacles: bool = True, closed: bool = True, wave_step: float = 0.0,
            carried: Texture | None = None) -> None:
        """Apply pressure gradient subtraction.

        Args:
            velocity: Current velocity field (RG32F)
            pressure: Pressure field (R32F)
            obstacle: Obstacle mask (R8, CLAMP_TO_BORDER=1)
            cell: A cell's width and height, L
            has_obstacles: When False, skip obstacle texture reads for performance
            closed: The walls closed (the pressure beyond them the cell's), else open (its negative beyond them)
            wave_step: The pressure wave's c dt / 2 (L) at an open wall (walls_2d.glsl); 0 none
            carried: The pressure wave's carried pressure q_old (R32F), the open wall's known part; None no wave
        """
        if not self.allocated or not self.shader_program:
            logger.warning("Gradient shader not allocated or shader program missing.")
            return
        if not velocity.allocated or not pressure.allocated or not obstacle.allocated:
            logger.warning("Gradient shader: input texture(s) not allocated.")
            return

        glUseProgram(self.shader_program)

        # Obstacle flag
        glUniform1i(self.get_uniform_loc("uHasObstacles"), int(has_obstacles))
        glUniform1i(self.get_uniform_loc("uClosed"), int(closed))
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave_step)
        glUniform1i(self.get_uniform_loc("uWave"), int(carried is not None))

        # Bind textures
        velocity.bind(0)
        pressure.bind(1)
        obstacle.bind(2)
        if carried is not None:
            carried.bind(3)

        # 1 / (2 × the cell), L: a central difference over two cells
        half_rdx_x = 0.5 / cell[0]
        half_rdx_y = 0.5 / cell[1]
        glUniform2f(self.get_uniform_loc("uHalfRdxInv"), half_rdx_x, half_rdx_y)

        draw_quad()
