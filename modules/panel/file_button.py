"""The file button of a part with settings files, the setup's in the header and a tab's in the tab bar: the textbook
file menu."""

from __future__ import annotations

import inspect
from enum import IntEnum
from typing import Any, Callable

from nicegui import ui

from .controls import generate_label
from .settings_file import Ask, SettingsFile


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


def file_button(file: SettingsFile, *, compact: bool = False) -> ui.button:
    """Part *file.part*'s file button, in the current slot: a folder icon, amber while the values differ from the
    file; its tooltip names the part and the loaded file. Its menu names the loaded file first, then
    lists the files, a check on the loaded one and a star on the startup one; a pick loads it, asking "Discard changes?" first when there are any; the loaded one is no pick. Then Save, Save as…, Revert (which
    asks as a pick does), Set as startup and Delete…;
    *compact* makes it small, for the tab bar. Its dialogs open in the slot it is built in, not in the menu, which
    is gone once an item is picked."""
    label: str = generate_label(file.part)
    slot = ui.context.slot
    discard: Ask = confirm("Discard changes?", "Discard")

    def notify(ok: bool, done: str, failed: str) -> None:
        ui.notify(done if ok else failed, type="positive" if ok else "negative")

    def pick(name: str) -> None:
        file.pick(name, discard,
                  lambda ok: notify(ok, f"Loaded {label} '{name}'", f"{label} '{name}' could not be loaded"))

    def save() -> None:
        if file.name is None:
            save_as()
            return
        notify(file.save(), f"Saved {label} '{file.name}'", f"{label} '{file.name}' could not be saved")

    def save_as() -> None:
        with slot, ui.dialog() as dialog, ui.card().classes("min-w-[300px]"):
            ui.label(f"Save {label} as").classes("text-lg font-bold")
            name_input = ui.input(label=f"{label} name", value=file.name or "").props("dense outlined autofocus")

            def done() -> None:
                name = (name_input.value or "").strip()
                try:
                    ok = file.save_as(name)
                except ValueError:
                    ui.notify("Invalid name: empty, a slash or a leading dot", type="negative")
                    return
                notify(ok, f"Saved {label} '{name}'", f"{label} '{name}' could not be saved")
                if ok:
                    dialog.close()

            with ui.row().classes("w-full justify-end gap-2"):
                dialog_button("Cancel", dialog.close)
                dialog_button("Save", done, ActionRole.MAIN)
            name_input.on("keydown.enter", lambda _: done())
        dialog.open()

    def revert() -> None:
        name = file.name
        file.revert(discard,
                    lambda ok: notify(ok, f"Reverted {label} to '{name}'", f"{label} '{name}' could not be loaded"))

    def set_startup() -> None:
        file.set_startup()
        ui.notify(f"{label} '{file.name}' loads on the next start", type="positive")

    def delete() -> None:
        name = file.name

        def gone() -> None:
            file.delete()
            ui.notify(f"Deleted {label} '{name}'", type="info")

        with slot:
            confirm(f"Delete {label} '{name}'?", "Delete")(gone)

    with ui.button(color=None).props("dense flat no-caps :ripple=false" + (" size=sm" if compact else "")).classes(
            "poser-icon-button poser-file-button min-w-0") as button:
        ui.icon("o_folder")
        tooltip = ui.tooltip()
        menu = ui.menu().props("auto-close").classes("poser-file-menu")

    def fill() -> None:
        """The menu, from the files as they are now, the loaded file's name first."""
        menu.clear()
        startup: str = file.startup()
        loaded: bool = file.name is not None
        with menu:
            ui.label(loaded_name()).classes("poser-file-menu-name")
            for name in file.names():
                with ui.menu_item(on_click=lambda _, name=name: pick(name)).props("dense"):
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        ui.icon("check").classes("" if name == file.name else "invisible")
                        ui.label(name).classes("flex-1")
                        ui.icon("star", color="primary").classes("" if name == startup else "invisible")
            ui.separator()
            for caption, action, enabled in (("Save", save, True), ("Save as…", save_as, True),
                                             ("Revert", revert, loaded), ("Set as startup", set_startup, loaded),
                                             ("Delete…", delete, loaded)):
                item = ui.menu_item(caption, on_click=action).props("dense")
                if not enabled:
                    item.props("disable")

    menu.on("before-show", lambda _: fill())

    def loaded_name() -> str:
        return file.name if file.name is not None else "—"

    def show() -> None:
        tooltip.set_text(f"{label} file: {loaded_name()}")
        if file.changed:
            button.classes(add="poser-file-changed")
        else:
            button.classes(remove="poser-file-changed")

    show()
    file.on_change.add_callback(show)
    ui.context.client.on_delete(lambda: file.on_change.remove_callback(show))
    return button
