"""Divergence3D - the divergence of the velocity on the cells' faces, less the expansion's."""
from __future__ import annotations

from OpenGL.GL import glUniform1f, glUniform1i, glUseProgram

from modules.gl import StorageBuffer, Texture3D, ComputeShader
from .face_binding import Cell, bind_cell, bind_faces, bind_obstacle, bind_walls, bind_wave


class Divergence3D(ComputeShader):
    """Per cell, its six faces' one-cell differences over h, less the expansion's φ where there is one."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, faces: Texture3D, obstacle: Texture3D,
            divergence_out: Texture3D, cell: Cell, has_obstacles: bool = True,
            closed: tuple[bool, bool, bool] = (True, True, True),
            expansion: tuple[Texture3D, float, StorageBuffer | None] | None = None, wave_step: float = 0.0,
            divergence_old: Texture3D | None = None, carried: Texture3D | None = None) -> None:
        """The velocity's divergence into `divergence_out` (R16F at the cells, R32F with the pressure wave).

        Args:
            faces: The velocity's faces (`FaceVelocity`)
            obstacle: The obstacle mask (R8 at the cells)
            divergence_out: The divergence, 1/s
            cell: A cell's sides in L, x, y and z
            has_obstacles: Whether obstacle logic is active
            closed: Per axis, whether the walls are closed
            expansion: The expansion (R16F at the cells), its rate (1/s at full presence) and the buffer with its
                mean to take off (a closed box), or None for none; None for no expansion
            wave_step: The pressure wave's c dt / 2 (L), above 0 with `divergence_old` and `carried`: the wave's
                right-hand side, + D_old − q_old / (c dt / 2)² and the open wall's known part; 0 none
            divergence_old: D_old, the last step's projected faces' divergence (R32F)
            carried: q_old, the carried pressure, advected and rescaled (R32F)
        """
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        cells = (divergence_out.width, divergence_out.height, divergence_out.depth)
        bind_faces(self, faces, cells)
        bind_cell(self, cell)
        bind_obstacle(self, obstacle, has_obstacles)
        glUniform1i(self.get_uniform_loc('uHasExpansion'), int(expansion is not None))
        glUniform1i(self.get_uniform_loc('uSubtractMean'), int(expansion is not None and expansion[2] is not None))
        if expansion is not None:
            volume, rate, mean = expansion
            volume.bind(3)
            glUniform1f(self.get_uniform_loc('uExpansionRate'), rate)
            if mean is not None:
                mean.bind_base(1)
        wave: bool = wave_step > 0.0 and divergence_old is not None and carried is not None
        bind_walls(self, closed)
        bind_wave(self, wave_step, cell)
        glUniform1i(self.get_uniform_loc('uWave'), int(wave))
        if wave:
            assert divergence_old is not None and carried is not None
            divergence_old.bind(5)
            carried.bind(6)
            glUniform1f(self.get_uniform_loc('uCarriedWeight'), 1.0 / (wave_step * wave_step))
        self.bind_image_write(0, divergence_out)
        self.dispatch(*cells)
