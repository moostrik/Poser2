"""The file button in the header: every part's settings files in one textbook File menu."""

from __future__ import annotations

from typing import Callable

from nicegui import ui
from nicegui.slot import Slot

from .controls import generate_label
from .dialog import confirm
from .file_menu import FileMenu
from .settings_file import Ask, SettingsFile


class SettingsFileMenu(FileMenu):
    """A part's settings files in the menu (`FileMenu`), with the discard question before a load over changed values."""

    def __init__(self, file: SettingsFile, slot: Slot) -> None:
        super().__init__(generate_label(file.part), "Files", slot)
        self.file = file
        with slot:
            self.discard: Ask = confirm("Discard changes?", "Discard")

    def names(self) -> list[str]:
        return self.file.names()

    def loaded(self) -> str | None:
        return self.file.name

    def default(self) -> str | None:
        return self.file.default()

    def changed(self) -> bool:
        return self.file.changed

    def pick(self, name: str) -> None:
        self.file.pick(name, self.discard, lambda ok: self.notify_load(name, ok))

    def write(self, name: str, default: bool) -> bool:
        return self.file.save_as(name, default)

    def remove(self, name: str) -> None:
        self.file.delete(name)

    def make_default(self) -> None:
        self.file.set_default()


def file_button(files: list[SettingsFile]) -> ui.button:
    """The file button, in the current slot: a folder icon, amber while any part's values differ from its file; its
    tooltip names each part's loaded file. Its menu has a row per part, the setup first, naming the part and its loaded
    file, amber while unsaved, each opening the part's menu; with the setup alone the menu is the setup's.

    A part's menu is a `FileMenu` of its files, with a default and "Set as default"."""
    slot = ui.context.slot
    menus: dict[str, SettingsFileMenu] = {file.part: SettingsFileMenu(file, slot) for file in files}

    with ui.button(color=None).props("dense flat no-caps :ripple=false").classes(
            "poser-icon-button poser-file-button min-w-0") as button:
        ui.icon("o_folder")
        tooltip = ui.tooltip()
        menu = ui.menu().classes("poser-file-menu")

    def run(action: Callable[[], None]) -> None:
        """Close every menu, then act."""
        menu.close()
        action()

    def fill() -> None:
        """The menu, from the files as they are now."""
        menu.clear()
        with menu:
            if len(files) == 1:
                menus[files[0].part].items(run)
                return
            for file in files:
                with ui.menu_item(auto_close=False).props("dense"):
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        with ui.element("div").classes("flex-1 min-w-0"):
                            menus[file.part].named(f"{generate_label(file.part)} · {file.name or '—'}", file.name)
                        ui.icon("chevron_right")
                    with ui.menu().props('anchor="top end" self="top start"').classes("poser-file-menu"):
                        menus[file.part].items(run)

    menu.on("before-show", lambda _: fill())

    def show() -> None:
        tooltip.set_text(" · ".join(f"{generate_label(file.part)}: {file.name or '—'}" for file in files))
        if any(file.changed for file in files):
            button.classes(add="poser-file-changed")
        else:
            button.classes(remove="poser-file-changed")

    show()
    for file in files:
        file.on_change.add_callback(show)
    ui.context.client.on_delete(lambda: [file.on_change.remove_callback(show) for file in files])
    return button
