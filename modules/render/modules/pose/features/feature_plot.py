from enum import IntEnum
from typing import Callable, Generic, TypeVar

from modules.gl import Fbo, Text, clear_color
from modules.pose import BaseScalarFeature
from modules.utils import Color, Rect

from ....data_cache import DataCache
from .data_layer_settings import DataLayerSettingsProtocol, LayerMode, TRACK_COLOR_FEATURES

T = TypeVar('T')

# Where label i of n sits in a plot of the given rect: its text's (x, y) in pixels
LabelPlace = Callable[[int, int, Rect], tuple[int, int]]


class FeaturePlot(Generic[T]):
    """What a feature layer draws into and with: its mode, its colors, its plot and label Fbos, the data it last drew
    and its labels. A feature drawn per track takes the players' colors from `track_colors`, without it the settings'
    colors."""

    def __init__(self, mode: LayerMode, settings: DataLayerSettingsProtocol,
                 track_colors: Callable[[], list[Color]] | None,
                 feature_map: dict[IntEnum, type[BaseScalarFeature]], draw_labels: bool, font_size: int) -> None:
        self._mode: LayerMode = mode
        self.settings: DataLayerSettingsProtocol = settings
        self._track_colors: Callable[[], list[Color]] | None = track_colors
        self.feature_map: dict[IntEnum, type[BaseScalarFeature]] = feature_map
        self._font_size: int = font_size
        self._was_active: bool = False

        self.fbo: Fbo = Fbo()
        self._label_fbo: Fbo = Fbo()
        self.data_cache: DataCache[T] = DataCache[T]()
        self._labels: list[str] = []
        self._look: tuple | None = None         # the settings it was last drawn with
        self.draw_labels: bool = draw_labels
        self._text: Text = Text()

    @property
    def active(self) -> bool:
        """Whether the settings' mode is this plot's."""
        return self.settings.mode == self._mode

    def allocate(self, width: int, height: int, internal_format: int) -> None:
        self.fbo.allocate(width, height, internal_format)
        self._label_fbo.allocate(width, height, internal_format)
        self._text.allocate(font_size=self._font_size)
        self._labels = []
        self._look = None

    def deallocate(self) -> None:
        self.fbo.deallocate()
        self._label_fbo.deallocate()
        self._text.deallocate()

    def clear(self) -> None:
        """Forget the data it last drew and its labels."""
        self.data_cache = DataCache[T]()
        self._labels = []

    def changed(self) -> bool:
        """Whether the plot is to be drawn again: the data, or a setting it is drawn with, is another than at the last
        call."""
        s: DataLayerSettingsProtocol = self.settings
        look: tuple = (s.feature_field, s.angle_offset, s.line_width, s.line_smooth, s.use_scores, s.render_labels, self.colors())
        restyled: bool = look != self._look
        if restyled:
            self._look = look
            self._labels = []
        return restyled or self.data_cache.changed

    def update_active(self) -> bool:
        """Whether it is active this tick; it clears when it stops being active."""
        active = self.active
        if self._was_active and not active:
            self.clear()
        self._was_active = active
        return active

    def draw(self) -> None:
        if not self.active:
            return
        if self.fbo.allocated:
            self.fbo.draw()
            if self.draw_labels and self.settings.render_labels:
                self._label_fbo.draw()

    def colors(self) -> list[tuple[float, float, float, float]]:
        """The line colors: the history color, the players' colors for a feature drawn per track, or the left and
        right colors."""
        s: DataLayerSettingsProtocol = self.settings
        if s.use_history_color:
            return [s.history.to_tuple()]
        if self._track_colors is not None and self.feature_map[s.feature_field] in TRACK_COLOR_FEATURES:
            return [c.to_tuple() for c in self._track_colors()]
        return [s.left.to_tuple(), s.right.to_tuple()]

    def update_labels(self, labels: list[str], place: LabelPlace) -> None:
        """Draw the labels, each at its place, while they are shown (`draw_labels`), the settings ask for them, and they
        changed."""
        if not self.draw_labels or not self.settings.render_labels or labels == self._labels:
            return
        fbo = self._label_fbo
        rect = Rect(0, 0, fbo.width, fbo.height)
        colors = self.colors()

        fbo.begin()
        clear_color()
        for i, string in enumerate(labels):
            x, y = place(i, len(labels), rect)
            self._text.draw_box_text(
                x, y, string, Color(*colors[i % len(colors)]), Color(0.0, 0.0, 0.0, 0.66),
                screen_width=fbo.width, screen_height=fbo.height
            )
        fbo.end()
        self._labels = labels
