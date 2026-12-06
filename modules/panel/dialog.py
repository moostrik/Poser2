"""The panel's dialogs and their buttons, each in the color of what it does."""

from __future__ import annotations

import inspect
from enum import IntEnum
from typing import Any, Callable

from nicegui import ui

from .settings_file import Ask


class ActionRole(IntEnum):
    """What an action does, which its color says: white for the rest, green for a dialog's main action, red for one
    that stops or loses something."""
    PLAIN = 0
    MAIN = 1
    DESTRUCTIVE = 2


ROLE_CLASSES: dict[ActionRole, str] = {
    ActionRole.PLAIN: "",
    ActionRole.MAIN: "poser-action-main",
    ActionRole.DESTRUCTIVE: "poser-action-destructive",
}


def dialog_button(text: str, on_click: Callable[..., Any], role: ActionRole = ActionRole.PLAIN) -> ui.button:
    """A dialog's button: the panel's button (`.poser-button` in panel.css), its edge and word in *role*'s color."""
    return ui.button(text, on_click=on_click, color=None).props("unelevated no-caps :ripple=false").classes(
        f"poser-button {ROLE_CLASSES[role]}")


def confirm(question: str, action: str, role: ActionRole = ActionRole.DESTRUCTIVE) -> Ask:
    """An `Ask`: a dialog in the current slot with *question*, Cancel and *action* in *role*'s color; *action* calls
    what it is given, and awaits it when it is a coroutine function."""
    slot = ui.context.slot

    def ask(on_yes: Callable[[], Any]) -> None:
        with slot, ui.dialog() as dialog, ui.card():
            ui.label(question)
            with ui.row().classes("w-full justify-end gap-2"):
                dialog_button("Cancel", dialog.close)

                async def yes() -> None:
                    dialog.close()
                    result = on_yes()
                    if inspect.isawaitable(result):
                        await result

                dialog_button(action, yes, role)
        dialog.open()

    return ask
