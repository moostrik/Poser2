"""Divergence shader - Compute divergence of velocity field."""

from OpenGL.GL import glUniform1f, glUniform1i, glUniform2f, glUniform4f, glUseProgram
from modules.gl import Shader, StorageBuffer, draw_quad, Texture
from ...pressure_wave import WaveStep

import logging
logger = logging.getLogger(__name__)


class Divergence(Shader):
    """Compute velocity field divergence."""

    def __init__(self) -> None:
        super().__init__()

    def use(self, velocity: Texture, obstacle: Texture, cell: tuple[float, float],
            has_obstacles: bool = True, expansion: Texture | None = None, rate: float = 0.0,
            mean: StorageBuffer | None = None, closed: bool = True, wave: WaveStep | None = None,
            carried: Texture | None = None) -> None:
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
            wave: The pressure wave's step, with `carried`: its right-hand side, the carried pressures at
                `wave.rhs_weights` taken off, and the open wall's known part; None none
            carried: The carried pressures (RGBA32F, pressure_wave.py), advected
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

        on: bool = wave is not None and carried is not None
        glUniform1i(self.get_uniform_loc("uWave"), int(on))
        glUniform1f(self.get_uniform_loc("uWaveStep"), wave.wall_step if wave is not None and on else 0.0)
        if on:
            assert wave is not None and carried is not None
            carried.bind(4)
            glUniform4f(self.get_uniform_loc("uRhsWeights"), *wave.rhs_weights)
            glUniform4f(self.get_uniform_loc("uWallWeights"), *wave.wall_weights)

        draw_quad()
