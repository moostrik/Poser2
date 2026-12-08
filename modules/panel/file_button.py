"""The file button in the header: the settings files in one textbook File menu."""

from __future__ import annotations

from nicegui import ui
from nicegui.slot import Slot

from .dialog import confirm
from .file_menu import FileMenu
from .settings_file import Ask, SettingsFile


class SettingsFileMenu(FileMenu):
    """The settings files in the menu (`FileMenu`), with the discard question before a load over changed values."""

    def __init__(self, file: SettingsFile, slot: Slot) -> None:
        super().__init__("Settings", "Files", slot)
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


def file_button(file: SettingsFile) -> ui.button:
    """The file button, in the current slot: a folder icon, amber while the values differ from the loaded settings
    file; its tooltip names the loaded file. Its menu is the settings files' `FileMenu`, with a default and "Set as
    default"."""
    actions = SettingsFileMenu(file, ui.context.slot)

    with ui.button(color=None).props("dense flat no-caps :ripple=false").classes(
            "poser-icon-button poser-file-button min-w-0") as button:
        ui.icon("o_folder")
        tooltip = ui.tooltip()
        actions.menu()

    def show() -> None:
        tooltip.set_text(f"Settings: {file.name or '—'}")
        if file.changed:
            button.classes(add="poser-file-changed")
        else:
            button.classes(remove="poser-file-changed")

    show()
    file.on_change.add_callback(show)
    ui.context.client.on_delete(lambda: file.on_change.remove_callback(show))
    return button
