"""DragNumber — the settings panel's number, its digits dragged per place (see ``drag_number.js``).

Quasar has no draggable number: a QInput only types. This one steps the dragged digit's place and types on a click.
"""

from __future__ import annotations

from typing import Callable

from nicegui.element import Element


CHANGE_THROTTLE = 0.05  # seconds between changes sent while dragging; the last one always arrives
UNBOUNDED_DIGITS = 4    # the whole digits a number without a min or a max has room for, besides its sign


def widest_text(min: float | None, max: float | None, decimals: int) -> int:
    """The characters of the widest text a number between *min* and *max* shows with *decimals*; an open end has
    room for a sign and `UNBOUNDED_DIGITS` whole digits."""
    unbounded: int = 1 + UNBOUNDED_DIGITS + (decimals + 1 if decimals else 0)
    low: int = len(f"{min:.{decimals}f}") if min is not None else unbounded
    high: int = len(f"{max:.{decimals}f}") if max is not None else unbounded
    return low if low > high else high


class DragNumber(Element, component="drag_number.js"):
    """A number whose digits are dragged, reporting its value through ``on_change`` while the user changes it.

    The client shows its own value while the user changes it; ``set_value`` both updates the shown value and tells
    the client to drop its own, so answer every change with ``set_value``. With *bar*, a min and a max, a small
    upright bar beside the value shows where it sits in its range. Its digits and its editor are *width* characters
    wide, by default its widest text (`widest_text`), so neither a new value nor an edit changes its width.
    """

    def __init__(self, value: float, *, min: float | None, max: float | None, step: float, decimals: int,
                 readonly: bool, bar: bool = False, width: int | None = None) -> None:
        super().__init__()
        self._props["value"] = value
        self._props["min"] = min
        self._props["max"] = max
        self._props["step"] = step
        self._props["decimals"] = decimals
        self._props["readonly"] = readonly
        self._props["bar"] = bar and min is not None and max is not None
        self._props["revision"] = 0
        self._props["width"] = width if width is not None else widest_text(min, max, decimals)

    def set_value(self, value: float) -> None:
        """Show *value* and drop any value the client holds from the user's last change."""
        self._props["value"] = value
        self._props["revision"] += 1
        self.update()

    def set_decimals(self, decimals: int) -> None:
        """Show the value with *decimals* decimals."""
        if self._props["decimals"] != decimals:
            self._props["decimals"] = decimals
            self.update()

    def on_change(self, callback: Callable[[float], None]) -> DragNumber:
        """Call *callback* with the value as the user changes it, throttled."""
        self.on("change", lambda e: callback(e.args), [None], throttle=CHANGE_THROTTLE)
        return self
