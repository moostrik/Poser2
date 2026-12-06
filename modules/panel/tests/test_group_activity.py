"""A group with `active_when` follows its parent's field: inactive while the field holds another value or the parent is
inactive, told at each change, and its controls unbound with it; no page is built."""

import unittest
from enum import IntEnum

from modules.settings import BaseSettings, Field, Group

from ..controls import Control, GroupActivity


class Solver(IntEnum):
    JACOBI = 0
    SOR = 1


class Sor(BaseSettings):
    omega = Field(1.5)


class Pressure(BaseSettings):
    solver = Field(Solver.JACOBI)
    sor = Group(Sor, active_when=("solver", Solver.SOR))


class FakeControl(Control):
    """Builds nothing, shows nothing."""

    def build(self) -> None:
        pass

    def show(self, value) -> None:
        pass


class TestGroupActivity(unittest.TestCase):
    def setUp(self) -> None:
        self.pressure = Pressure()
        self.pressure.initialize()
        self.told: list[bool] = []
        hint = getattr(Pressure, "sor").active_when
        self.activity = GroupActivity(self.pressure, self.pressure.sor, hint, self.told.append)
        self.activity.show(self.activity.shown)

    def test_the_solver_greys_and_ungreys_the_group(self) -> None:
        self.assertTrue(self.pressure.sor.inactive)
        self.pressure.solver = Solver.SOR
        self.assertFalse(self.pressure.sor.inactive)
        self.pressure.solver = Solver.JACOBI
        self.assertTrue(self.pressure.sor.inactive)
        self.assertEqual(self.told, [True, False, True])

    def test_an_inactive_parent_keeps_the_group_inactive(self) -> None:
        self.pressure.set_inactive()
        self.pressure.solver = Solver.SOR
        self.assertTrue(self.pressure.sor.inactive)

    def test_the_unbind_ends_its_bind_and_its_controls(self) -> None:
        inner = FakeControl(self.pressure.sor, "omega", self.pressure.sor.fields["omega"])
        self.activity.controls.append(inner)
        self.activity.unbind()
        self.assertEqual(self.activity.controls, [])
        self.assertEqual(inner._watched, [])
        self.pressure.solver = Solver.SOR
        self.assertEqual(self.told, [True])


if __name__ == "__main__":
    unittest.main()
