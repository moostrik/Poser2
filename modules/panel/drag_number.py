"""DragNumber — the settings panel's number, its digits dragged per place (see ``drag_number.js``).

Quasar has no draggable number: a QInput only types. This one steps the dragged digit's place and types on a click.
"""

from __future__ import annotations

from typing import Callable

from nicegui.element import Element


CHANGE_THROTTLE = 0.05  # seconds between changes sent while dragging; the last one always arrives


class DragNumber(Element, component="drag_number.js"):
    """A number whose digits are dragged, reporting its value through ``on_change`` while the user changes it.

    The client shows its own value while the user changes it; ``set_value`` both updates the shown value and tells
    the client to drop its own, so answer every change with ``set_value``. With *bar*, a min and a max, a small
    upright bar beside the value shows where it sits in its range.
    """

    def __init__(self, value: float, *, min: float | None, max: float | None, step: float, decimals: int,
                 readonly: bool, bar: bool = False) -> None:
        super().__init__()
        self._props["value"] = value
        self._props["min"] = min
        self._props["max"] = max
        self._props["step"] = step
        self._props["decimals"] = decimals
        self._props["readonly"] = readonly
        self._props["bar"] = bar and min is not None and max is not None
        self._props["revision"] = 0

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
