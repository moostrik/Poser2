"""Divergence3D - the divergence of the velocity on the cells' faces, less the expansion's."""
from __future__ import annotations

from OpenGL.GL import glUniform1f, glUniform1i, glUniform4f, glUseProgram

from modules.gl import StorageBuffer, Texture3D, ComputeShader
from ...pressure_wave import WaveStep
from .face_binding import Cell, bind_cell, bind_faces, bind_obstacle, bind_walls, bind_wave


class Divergence3D(ComputeShader):
    """Per cell, its six faces' one-cell differences over h, less the expansion's φ where there is one."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, faces: Texture3D, obstacle: Texture3D,
            divergence_out: Texture3D, cell: Cell, has_obstacles: bool = True,
            closed: tuple[bool, bool, bool] = (True, True, True),
            expansion: tuple[Texture3D, float, StorageBuffer | None] | None = None, wave: WaveStep | None = None,
            carried: Texture3D | None = None) -> None:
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
            wave: The pressure wave's step, with `carried`: its right-hand side, the carried pressures at
                `wave.rhs_weights` taken off, and the open wall's known part; None none
            carried: The carried pressures (RGBA32F, pressure_wave.py), advected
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
        on: bool = wave is not None and carried is not None
        bind_walls(self, closed)
        bind_wave(self, wave.wall_step if wave is not None and on else 0.0, cell)
        glUniform1i(self.get_uniform_loc('uWave'), int(on))
        if on:
            assert wave is not None and carried is not None
            carried.bind(6)
            glUniform4f(self.get_uniform_loc('uRhsWeights'), *wave.rhs_weights)
            glUniform4f(self.get_uniform_loc('uWallWeights'), *wave.wall_weights)
        self.bind_image_write(0, divergence_out)
        self.dispatch(*cells)
