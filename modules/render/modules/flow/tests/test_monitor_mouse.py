"""The 3D monitor's mouse: a scroll steps one of the final picture's layers and stays inside the volume; a
drag turns its orbit; a reset brings the front view at the middle layer back. Both write the monitor's
settings, so the panel shows them and a settings file keeps them. The flat monitor has no mouse."""

import unittest

from modules.window import MouseButton
from modules.render import FlowStage, Monitor2DLayer, Monitor2DLayerSettings, Monitor3DLayer, Monitor3DLayerSettings


class MonitorMouseTest(unittest.TestCase):
    def test_a_flat_monitor_has_no_mouse(self) -> None:
        monitor = Monitor2DLayer(FlowStage.VIEW, Monitor2DLayerSettings())
        for name in ('drag', 'scroll', 'reset_view'):
            self.assertFalse(hasattr(monitor, name))

    def test_a_scroll_steps_one_layer_and_stays_inside(self) -> None:
        monitor = Monitor3DLayer(FlowStage.FLUID, Monitor3DLayerSettings())
        settings = monitor.settings.advanced
        monitor.scroll(1, 16)
        self.assertAlmostEqual(settings.slice_position, 9.5 / 16)
        monitor.scroll(100, 16)
        self.assertAlmostEqual(settings.slice_position, 15.5 / 16)
        monitor.scroll(-100, 16)
        self.assertAlmostEqual(settings.slice_position, 0.5 / 16)

    def test_a_drag_turns_and_a_reset_brings_the_front_view_back(self) -> None:
        monitor = Monitor3DLayer(FlowStage.FLUID, Monitor3DLayerSettings())
        orbit = monitor.settings.advanced.orbit
        monitor.drag(0.2, 0.1, MouseButton.LEFT)
        monitor.drag(0.0, -0.2, MouseButton.RIGHT)
        self.assertNotEqual((orbit.yaw, orbit.zoom), (0.0, 1.0))
        monitor.scroll(3, 16)
        monitor.reset_view()
        self.assertEqual((orbit.yaw, orbit.pitch, orbit.zoom, monitor.settings.advanced.slice_position), (0.0, 0.0, 1.0, 0.5))


if __name__ == '__main__':
    unittest.main()
