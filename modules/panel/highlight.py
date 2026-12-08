"""Highlight — the colors a group can be highlighted in, from the panel (PANEL.md, Groups)."""

from enum import IntEnum


class Highlight(IntEnum):
    """A group's highlight: one of a highlighter marker's colors, its CSS class `poser-hue-<name>` (panel.css)."""
    YELLOW = 0
    PINK = 1
    GREEN = 2
    BLUE = 3
    PURPLE = 4

    @property
    def css(self) -> str:
        """The class that gives a group this hue."""
        return f"poser-hue-{self.name.lower()}"
