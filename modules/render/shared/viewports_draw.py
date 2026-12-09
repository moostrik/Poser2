"""The viewports in a flow app's main window: their monitors' layers, the panels' grid, and the panels or the output drawn."""

from typing import Callable, Protocol

from OpenGL.GL import GL_RGBA, glViewport

from modules.gl import BlendState, clear_color, shaders
from modules.settings import Field
from modules.utils import Color, Point2f, Rect, fit
from ..layer_base import LayerBase
from ..subdivision import Subdivision, SubdivisionRow, best_grid, grid_cell_aspect_ratio, make_subdivision
from ..viewports import Monitor, Viewports, OUTPUT_VIEWPORT
from ..general.screen_recording import ScreenRecordingSource

BORDER: Color = Color(0.4, 0.4, 0.4)    # the border around each monitor in the main window, so a black layer shows
BORDER_WIDTH: float = 2.0       # px

MonitorSize = Callable[[Monitor], tuple[int, int]]
"""The shape a monitor is drawn at (pixels), from the app's chain."""
LayerSize = Callable[[int], tuple[int, int, int] | None]
"""A chain place's allocation, width, height and GL format; None for a panel-sized place."""


class OperatorWindow(Protocol):
    """The main window's settings the viewports read."""
    operator_background: Field[Color]


class ViewportsDraw:
    """The viewports' part of the render: it allocates and frees the monitors' layers as the stacks change, lays the
    panels out in the grid that shows what they hold largest, and draws the panels or the output alone."""

    def __init__(self, viewports: Viewports, window: OperatorWindow, monitor_size: MonitorSize, layer_size: LayerSize,
                 output_size: tuple[int, int]) -> None:
        """`monitor_size` and `layer_size` are the app's chain's; `output_size` the shape of a panel with no monitor."""
        self.viewports: Viewports = viewports
        self.window: OperatorWindow = window
        self._monitor_size: MonitorSize = monitor_size
        self._layer_size: LayerSize = layer_size
        self._output_size: tuple[int, int] = output_size

        self._window_size: tuple[int, int] = (0, 0)     # window 0's, from allocate on
        self._panel_aspect_ratios: list[float] = self._read_panel_aspect_ratios()
        self.subdivision: Subdivision                   # made in allocate, at window 0's size
        self._border: shaders.StrokeRect = shaders.StrokeRect()

    # ========== The monitors' layers ==========

    def monitor_layers(self) -> list[tuple[int, LayerBase]]:
        """The monitors' own layers with their places; the final picture's layer is the chain's."""
        return [(monitor.place, layer) for monitor in self.viewports.monitors.values() if monitor.owned
                for layer in monitor.layers.values()]

    def allocate(self, window_size: tuple[int, int]) -> None:
        """The panels' grid for window 0's size and every monitor's layers."""
        self._window_size = window_size
        self.subdivision = self._make_layout()
        for place, layer in self.monitor_layers():
            self._allocate_layer(place, layer)
        self._border.allocate()

    def deallocate(self) -> None:
        for _, layer in self.monitor_layers():
            layer.deallocate()
        self._border.deallocate()

    def update(self) -> None:
        """The stacks as their lists have them: a monitor placed since the last tick allocated, one whose layer was
        removed deallocated; then the grid made again when a panel's shape changed."""
        changes = self.viewports.update()
        for monitor in changes.removed:
            if monitor.owned:
                for layer in monitor.layers.values():
                    layer.deallocate()
        for monitor in changes.added:
            if monitor.owned:
                for layer in monitor.layers.values():
                    self._allocate_layer(monitor.place, layer)

        aspect_ratios: list[float] = self._read_panel_aspect_ratios()
        if aspect_ratios != self._panel_aspect_ratios:
            self._panel_aspect_ratios = aspect_ratios
            self._layout()

    def resize(self, width: int, height: int) -> None:
        """Window 0's new size: the grid made again for it."""
        self._window_size = (width, height)
        self._layout()

    def _allocate_layer(self, place: int, layer: LayerBase) -> None:
        """A monitor's layer at its size: a panel's, or the chain's."""
        size: tuple[int, int, int] | None = self._layer_size(place)
        if size is None:
            layer.allocate(*self.subdivision.get_allocation_size('panels', 0), GL_RGBA)
        else:
            layer.allocate(*size)

    def _layout(self) -> None:
        """The grid made again, and the panel-sized monitors allocated at its panels' size."""
        self.subdivision = self._make_layout()
        width, height = self.subdivision.get_allocation_size('panels', 0)
        for place, layer in self.monitor_layers():
            if self._layer_size(place) is None:
                layer.allocate(width, height, GL_RGBA)

    def _make_layout(self) -> Subdivision:
        width, height = self._window_size
        aspect_ratios: list[float] = self._panel_aspect_ratios
        columns, rows = best_grid(aspect_ratios, width, height)
        aspect_ratio: float = grid_cell_aspect_ratio(aspect_ratios, columns, rows, width, height)
        panels = SubdivisionRow(name='panels', columns=columns, rows=rows, src_aspect_ratio=aspect_ratio, padding=Point2f(1.0, 1.0))
        return make_subdivision([panels], width, height, True)

    def _read_panel_aspect_ratios(self) -> list[float]:
        """The shape of each viewport's panel, the shape of its lowest monitor; the output's where there is none."""
        output_width, output_height = self._output_size
        aspect_ratios: list[float] = []
        for viewport in self.viewports.panels:
            stack: list[Monitor] = self.viewports.stacks[viewport]
            width, height = self._monitor_size(stack[0]) if stack else self._output_size
            aspect_ratios.append(width / height)
        return aspect_ratios or [output_width / output_height]

    # ========== Drawing ==========

    def draw(self, width: int, height: int) -> None:
        """The main window: the output alone, as on a second screen, or each viewport's panel."""
        if self.viewports.panels == [OUTPUT_VIEWPORT]:
            self.draw_output(width, height)
        else:
            self._draw_panels(height)

    def draw_output(self, width: int, height: int) -> None:
        """The output: its monitors in order, each fit to `width` × `height` at its own shape."""
        clear_color()
        BlendState.set_blend_mode(BlendState.BlendMode.DISABLED)
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ADD)
        self._draw_fit(self.viewports.stacks[OUTPUT_VIEWPORT], 0, 0, width, height)
        BlendState.pop()

    def output_sources(self) -> list[ScreenRecordingSource]:
        """The output's monitors at their shapes, what the screen recording takes."""
        return [ScreenRecordingSource(monitor.layers[0], *self._monitor_size(monitor))
                for monitor in self.viewports.stacks[OUTPUT_VIEWPORT]]

    def _draw_panels(self, height: int) -> None:
        """Each viewport's panel, side by side or stacked, on the operator's background."""
        background: Color = self.window.operator_background
        clear_color(background.r, background.g, background.b, 1.0)
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        for index, viewport in enumerate(self.viewports.panels):
            rect: Rect = self.subdivision.get_rect('panels', index)
            self._draw_fit(self.viewports.stacks[viewport], rect.x, height - rect.y - rect.height, rect.width, rect.height, True)

    def _draw_fit(self, stack: list[Monitor], x: float, y: float, width: float, height: float, border: bool = False) -> None:
        """Draw each monitor of a viewport's stack into a GL rect (origin bottom left) at its own shape, centered; with
        `border`, a border around each."""
        if width <= 0 or height <= 0:
            return
        for monitor in stack:
            fit_x, fit_y, fit_width, fit_height = fit(*self._monitor_size(monitor), width, height)
            glViewport(int(x + fit_x), int(y + fit_y), int(fit_width), int(fit_height))
            monitor.layers[0].draw()
            if border:
                self._draw_border(fit_width, fit_height)

    def _draw_border(self, width: float, height: float) -> None:
        """A border around the current GL viewport, `width` by `height` pixels."""
        if width <= 0 or height <= 0:
            return
        BlendState.push()
        BlendState.set_blend_mode(BlendState.BlendMode.ALPHA)
        self._border.use(Rect(0.0, 0.0, 1.0, 1.0), BORDER, BORDER_WIDTH / width, BORDER_WIDTH / height)
        BlendState.pop()
