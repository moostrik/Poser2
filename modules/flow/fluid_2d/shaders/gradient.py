"""Gradient shader - Subtract pressure gradient from velocity."""

from OpenGL.GL import glUniform1f, glUniform1i, glUniform2f, glUniform4f, glUseProgram
from modules.gl import Shader, draw_quad, Texture
from ...pressure_wave import WaveStep

import logging
logger = logging.getLogger(__name__)


class Gradient(Shader):
    """Subtract pressure gradient from velocity (projection step)."""

    def __init__(self) -> None:
        super().__init__()

    def use(self, velocity: Texture, pressure: Texture, obstacle: Texture, cell: tuple[float, float],
            has_obstacles: bool = True, closed: bool = True, wave: WaveStep | None = None,
            carried: Texture | None = None) -> None:
        """Apply pressure gradient subtraction.

        Args:
            velocity: Current velocity field (RG32F)
            pressure: Pressure field (R32F)
            obstacle: Obstacle mask (R8, CLAMP_TO_BORDER=1)
            cell: A cell's width and height, L
            has_obstacles: When False, skip obstacle texture reads for performance
            closed: The walls closed (the pressure beyond them the cell's), else open (its negative beyond them)
            wave: The pressure wave's step, with `carried`: the open wall absorbing (walls_2d.glsl); None none
            carried: The carried pressures (RGBA32F, pressure_wave.py), the open wall's known part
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
        on: bool = wave is not None and carried is not None
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave.wall_step if wave is not None and on else 0.0)
        glUniform1i(self.get_uniform_loc("uWave"), int(on))
        if wave is not None and on:
            glUniform4f(self.get_uniform_loc("uWallWeights"), *wave.wall_weights)

        # Bind textures
        velocity.bind(0)
        pressure.bind(1)
        obstacle.bind(2)
        if on and carried is not None:
            carried.bind(3)

        # 1 / (2 × the cell), L: a central difference over two cells
        half_rdx_x = 0.5 / cell[0]
        half_rdx_y = 0.5 / cell[1]
        glUniform2f(self.get_uniform_loc("uHalfRdxInv"), half_rdx_x, half_rdx_y)

        draw_quad()
