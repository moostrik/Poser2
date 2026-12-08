"""The preset icon of a group that takes presets, opening the group's presets in the menu of named files."""

from __future__ import annotations

from typing import Callable

from nicegui import ui
from nicegui.slot import Slot

from .file_menu import FileMenu
from .presets import Presets


class PresetMenu(FileMenu):
    """The presets of the group at *path* in the menu (`FileMenu`): no default, a pick loads at once, the check the
    preset last loaded or saved there."""

    def __init__(self, presets: Presets, path: str, label: str, slot: Slot) -> None:
        super().__init__(f"{label} preset", "Presets", slot)
        self.presets = presets
        self.path = path

    def names(self) -> list[str]:
        return self.presets.names(self.path)

    def loaded(self) -> str | None:
        return self.presets.checked(self.path)

    def pick(self, name: str) -> None:
        self.notify_load(name, self.presets.load(self.path, name))

    def write(self, name: str, default: bool) -> bool:
        return self.presets.save(self.path, name)

    def remove(self, name: str) -> None:
        self.presets.delete(self.path, name)


def preset_button(presets: Presets, path: str, label: str) -> ui.icon:
    """The preset icon of the group at *path*, named *label*, in the current slot: a bare icon that opens its
    `PresetMenu`; a click on it does not fold the group it sits in."""
    slot = ui.context.slot
    actions = PresetMenu(presets, path, label, slot)
    with ui.icon("o_bookmarks").classes("poser-icon poser-preset-icon").tooltip("Presets") as icon:
        menu = ui.menu().classes("poser-file-menu")

    def run(action: Callable[[], None]) -> None:
        """Close the menu, then act."""
        menu.close()
        action()

    def fill() -> None:
        """The menu, from the presets as they are now."""
        menu.clear()
        with menu:
            actions.items(run)

    menu.on("before-show", lambda _: fill())
    icon.on("click.stop", lambda _: None)
    return icon
