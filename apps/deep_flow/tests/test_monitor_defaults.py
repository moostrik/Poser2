"""Each flow monitor's starting texture names a port of its stage: the view's a part's, the others' an output's."""

import unittest
from dataclasses import fields
from typing import get_type_hints

from apps.deep_flow.render.deep_flow_render import DOMAIN
from apps.deep_flow.render.layers import ViewLayer
from apps.deep_flow.settings import MONITORS, Monitor, ViewLayerSettings, ViewportSettings
from modules import render
from modules.flow import TextureKind


def outputs(output: type) -> list[str]:
    """The ports a stage's output declares, as `output.<field>`."""
    hints = get_type_hints(output, include_extras=True)
    return [f"output.{f.name}" for f in fields(output)
            if any(isinstance(meta, TextureKind) for meta in getattr(hints[f.name], '__metadata__', ()))]


class MonitorDefaultsTest(unittest.TestCase):
    def texture(self, kind: Monitor) -> str:
        return MONITORS[kind].defaults['texture']

    def test_the_view_shows_a_part_of_the_view(self) -> None:
        part, _, port = self.texture(Monitor.VIEW).partition('.')
        components = ViewLayer(ViewLayerSettings(), DOMAIN)._components()
        self.assertIn(port, components[part].ports)

    def test_each_other_stage_shows_an_output_of_its_own(self) -> None:
        for kind, output in ((Monitor.COLOR, render.ColorOutput), (Monitor.MOTION, render.MotionOutput),
                             (Monitor.BRIDGE, render.BridgeOutput), (Monitor.FLUID, render.FluidOutput)):
            with self.subTest(kind=kind.name):
                self.assertIn(self.texture(kind), outputs(output))

    def test_a_placed_monitor_starts_from_its_kinds_default(self) -> None:
        viewport = ViewportSettings()
        bridge_id = viewport.layers.add(Monitor.BRIDGE)
        self.assertEqual(getattr(viewport.layers.children[bridge_id], 'texture'), 'output.density')


if __name__ == '__main__':
    unittest.main()
