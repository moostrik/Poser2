"""The controls' bind on the mirror: a write shows in every open client's control at once, a client's own
commit is not shown back, and a closed client's controls hear nothing more."""

import unittest

from modules.settings import BaseSettings, Field

from ..controls import Control
from ..page import unbind


class Probe(BaseSettings):
    readout = Field(0.5, access=Field.DISPLAY)
    level = Field(0.0)
    paths = Field(["a"], access=Field.DISPLAY)
    path = Field("a", options=paths)


class FakeControl(Control):
    """Records what it was asked to show; builds nothing."""

    def build(self) -> None:
        self.shows: list = []

    def show(self, value) -> None:
        self.shows.append(value)


def client(probe: Probe) -> list[Control]:
    """One client's controls of the probe's fields."""
    return [FakeControl(probe, name, field) for name, field in probe.fields.items()]


class TestBind(unittest.TestCase):
    def setUp(self):
        self.probe = Probe()
        self.probe.initialize()

    def test_a_write_shows_in_every_open_client_and_not_in_a_closed_one(self):
        first, second = client(self.probe), client(self.probe)
        self.probe.readout = 1.0
        self.assertEqual((first[0].shows, second[0].shows), ([1.0], [1.0]))
        unbind(second)
        self.assertEqual(second, [])
        self.probe.readout = 2.0
        self.assertEqual(first[0].shows, [1.0, 2.0])

    def test_a_closed_clients_controls_hear_nothing(self):
        first, second = client(self.probe), client(self.probe)
        closed = list(second)
        unbind(second)
        self.probe.readout = 3.0
        self.probe.level = 4.0
        self.assertTrue(all(c.shows == [] for c in closed))
        self.assertEqual(first[0].shows, [3.0])
        self.assertEqual(first[1].shows, [4.0])

    def test_a_commit_shows_once_in_its_own_control_and_once_in_the_others(self):
        first, second = client(self.probe), client(self.probe)
        first[1].commit(5.0)
        self.assertEqual(first[1].shows, [5.0])          # commit's own show, not the bind's
        self.assertEqual(second[1].shows, [5.0])         # the other client, through the bind
        self.assertEqual(first[1].shown, 5.0)

    def test_an_options_field_is_bound_too(self):
        (control,) = [c for c in client(self.probe) if c.name == "path"]
        self.assertEqual(len(control._watched), 2)
        refreshed: list[bool] = []
        control.refresh = lambda: refreshed.append(True)     # the subclass reads the options in its refresh
        self.probe.paths = ["a", "b"]
        self.assertEqual(refreshed, [True])

    def test_an_init_field_binds_nothing(self):
        class Fixed(BaseSettings):
            port = Field(80, access=Field.INIT)

        fixed = Fixed()
        control = FakeControl(fixed, "port", fixed.fields["port"])
        self.assertFalse(control.bound)
        self.assertEqual(control._watched, [])


if __name__ == "__main__":
    unittest.main()
