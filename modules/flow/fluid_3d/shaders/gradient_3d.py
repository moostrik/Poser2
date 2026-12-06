"""Gradient3D - the pressure's gradient subtracted from the velocity on the cells' faces."""
from __future__ import annotations

from OpenGL.GL import glUniform1i, glUseProgram

from modules.gl import Texture3D, ComputeShader
from .face_binding import Cell, bind_cell, bind_face_writes, bind_faces, bind_obstacle, bind_walls, bind_wave


class Gradient3D(ComputeShader):
    """Each face less its two cells' pressure difference over h (the projection's last pass)."""

    WORKGROUP_SIZE_X = 8
    WORKGROUP_SIZE_Y = 8
    WORKGROUP_SIZE_Z = 4

    def use(self, source: Texture3D, pressure: Texture3D, obstacle: Texture3D, result: Texture3D,
            cell: Cell, has_obstacles: bool = True, closed: tuple[bool, bool, bool] = (True, True, True),
            wave_step: float = 0.0, carried: Texture3D | None = None) -> None:
        """v_new = v_old - grad(p) on the faces.

        Args:
            source: The faces before (`FaceVelocity`)
            pressure: The pressure (R32F at the cells)
            obstacle: The obstacle mask (R8 at the cells)
            result: The faces written
            cell: A cell's sides in L, x, y and z
            has_obstacles: Whether obstacle logic is active
            closed: Per axis, whether the walls are closed
            wave_step: The pressure wave's c dt / 2 (L) at an open wall (walls.glsl); 0 none
            carried: The pressure wave's carried pressure q_old (R32F), the open wall's known part; None no wave
        """
        if not self.allocated or not self.shader_program:
            return
        glUseProgram(self.shader_program)
        cells = (pressure.width, pressure.height, pressure.depth)
        bind_faces(self, source, cells)
        bind_cell(self, cell)
        bind_walls(self, closed)
        bind_obstacle(self, obstacle, has_obstacles)
        bind_face_writes(self, result)
        pressure.bind(0)
        bind_wave(self, wave_step, cell)
        glUniform1i(self.get_uniform_loc('uWave'), int(carried is not None))
        if carried is not None:
            carried.bind(3)
        self.dispatch(cells[0] + 1, cells[1] + 1, cells[2] + 1)
