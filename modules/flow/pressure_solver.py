"""The pressure solver: how a fluid's Poisson equation is solved, and each solver's settings, shared by the 2D and the
3D fluid."""

from enum import IntEnum

from modules.settings import BaseSettings, Field


class PressureSolver(IntEnum):
    """How the pressure's Poisson equation is solved each step, warm from the last step's pressure."""
    JACOBI = 0              # every cell from its neighbors' last values; five iterations a dispatch in shared memory
    SOR = 1                 # red-black Gauss–Seidel, over-relaxed: each color from the other's newest values
    MULTIGRID = 2           # V-cycles over the grid halved to a few cells, red-black Gauss–Seidel smoothing each level


class JacobiSettings(BaseSettings):
    """The Jacobi solver's settings."""
    iterations: Field[int]          = Field(40,     min=1,      max=60,     description="Jacobi iterations per step")


class SorSettings(BaseSettings):
    """The SOR solver's settings: red-black Gauss–Seidel, over-relaxed."""
    iterations: Field[int]          = Field(40,     min=1,      max=60,     description="Red-black sweeps per step")
    relaxation: Field[float]        = Field(1.8,    min=1.0,    max=1.85,   description="The over-relaxation factor omega; 1 = Gauss–Seidel; 1.95 diverged")


class MultigridSettings(BaseSettings):
    """The multigrid solver's settings."""
    cycles: Field[int]              = Field(1,      min=1,      max=8,      description="V-cycles per step")
