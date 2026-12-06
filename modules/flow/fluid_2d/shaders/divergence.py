"""Divergence shader - Compute divergence of velocity field."""

from OpenGL.GL import glUniform1f, glUniform1i, glUniform2f, glUseProgram
from modules.gl import Shader, StorageBuffer, draw_quad, Texture

import logging
logger = logging.getLogger(__name__)


class Divergence(Shader):
    """Compute velocity field divergence."""

    def __init__(self) -> None:
        super().__init__()

    def use(self, velocity: Texture, obstacle: Texture, cell: tuple[float, float],
            has_obstacles: bool = True, expansion: Texture | None = None, rate: float = 0.0,
            mean: StorageBuffer | None = None, closed: bool = True, wave_step: float = 0.0,
            divergence_old: Texture | None = None, carried: Texture | None = None) -> None:
        """Compute divergence.

        Args:
            velocity: Velocity field (RG32F)
            obstacle: Obstacle mask (R8, CLAMP_TO_BORDER=1)
            cell: A cell's width and height, L
            has_obstacles: When False, skip obstacle texture reads for performance
            expansion: The expansion (R16F), its rate × it taken off the divergence; None none
            rate: The expansion's rate, 1/s
            mean: The expansion's mean (ExpansionMean2D's, one float), taken off first (closed walls); None none
            closed: The walls closed, else open (walls_2d.glsl); the slip does not change the flux through a wall
            wave_step: The pressure wave's c dt / 2 (L), above 0 with `divergence_old` and `carried`: the wave's
                right-hand side, + D_old − q_old / (c dt / 2)² and the open wall's known part; 0 none
            divergence_old: D_old, the last step's projected velocity's divergence (R32F)
            carried: q_old, the carried pressure, advected and rescaled (R32F)
        """
        if not self.allocated or not self.shader_program:
            logger.warning("Divergence shader not allocated or shader program missing.")
            return
        if not velocity.allocated or not obstacle.allocated:
            logger.warning("Divergence shader: input texture(s) not allocated.")
            return

        glUseProgram(self.shader_program)

        # Obstacle flag
        glUniform1i(self.get_uniform_loc("uHasObstacles"), int(has_obstacles))
        glUniform1i(self.get_uniform_loc("uClosed"), int(closed))

        # Bind textures
        velocity.bind(0)
        obstacle.bind(1)

        # 1 / (2 × the cell), L: a central difference over two cells
        half_rdx_x = 0.5 / cell[0]
        half_rdx_y = 0.5 / cell[1]
        glUniform2f(self.get_uniform_loc("uHalfRdxInv"), half_rdx_x, half_rdx_y)

        has_expansion: bool = expansion is not None and expansion.allocated and rate != 0.0
        glUniform1i(self.get_uniform_loc("uHasExpansion"), int(has_expansion))
        if has_expansion:
            assert expansion is not None
            expansion.bind(2)
            glUniform1f(self.get_uniform_loc("uRate"), rate)
            glUniform1i(self.get_uniform_loc("uSubtractMean"), int(mean is not None))
            if mean is not None:
                mean.bind_base(1)

        wave: bool = wave_step > 0.0 and divergence_old is not None and carried is not None
        glUniform1i(self.get_uniform_loc("uWave"), int(wave))
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave_step)
        if wave:
            assert divergence_old is not None and carried is not None
            divergence_old.bind(3)
            carried.bind(4)
            glUniform1f(self.get_uniform_loc("uCarriedWeight"), 1.0 / (wave_step * wave_step))

        draw_quad()
