"""Highlight — the hues a group can be highlighted in, from the panel (PANEL.md, Groups)."""

from enum import IntEnum


class Highlight(IntEnum):
    """A group's highlight: one of a muted palette of even lightness, its CSS class `poser-hue-<name>` (panel.css)."""
    TEAL = 0
    CYAN = 1
    BLUE = 2
    INDIGO = 3
    PURPLE = 4
    ORCHID = 5

    @property
    def css(self) -> str:
        """The class that gives a group this hue."""
        return f"poser-hue-{self.name.lower()}"
