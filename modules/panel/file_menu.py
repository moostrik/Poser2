"""The menu of named files, one look for the settings file and a group's presets (PANEL.md, Settings files)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from nicegui import ui
from nicegui.slot import Slot

from .dialog import confirm, dialog_button


class FileMenu(ABC):
    """What a menu of named files does, with the notices and the dialogs, which open in *slot*: the button's, not the
    menu's, which is gone once an item is picked. *label* names the files in the notices and the dialogs, *heading*
    heads the names in the menu.

    The menu: a grey heading over the names, the loaded one checked, a pick loads it, a red delete icon at a row's
    right deletes it after a question, but on the default's; then Save and Save as… Save writes the loaded name, and
    with none it is Save as. A name differs from its values amber (`changed`), and the default carries a small outlined
    star at its upper right. A menu with a default adds "Set as default", and its Save as a "Set as default" box,
    ticked at first when the loaded name is the default."""

    def __init__(self, label: str, heading: str, slot: Slot) -> None:
        self.label = label
        self.heading = heading
        self.slot = slot

    # -- the files -----------------------------------------------------------------

    @abstractmethod
    def names(self) -> list[str]:
        """The names, sorted."""

    @abstractmethod
    def loaded(self) -> str | None:
        """The loaded name, which the menu checks and Save writes; None when none is."""

    def default(self) -> str | None:
        """The default name; None for files without one."""
        return None

    def changed(self) -> bool:
        """Whether the values differ from the loaded file."""
        return False

    @abstractmethod
    def pick(self, name: str) -> None:
        """Load *name*, with its notice."""

    @abstractmethod
    def write(self, name: str, default: bool) -> bool:
        """Write the values to *name*, which is then the loaded one and, with *default*, the default; whether it
        worked. Raises ``ValueError`` for a name the store refuses."""

    @abstractmethod
    def remove(self, name: str) -> None:
        """Delete *name*."""

    def make_default(self) -> None:
        """Make the loaded name the default."""

    # -- the actions ---------------------------------------------------------------

    def notify(self, ok: bool, done: str, failed: str) -> None:
        ui.notify(done if ok else failed, type="positive" if ok else "negative")

    def notify_load(self, name: str, ok: bool) -> None:
        self.notify(ok, f"Loaded {self.label} '{name}'", f"{self.label} '{name}' could not be loaded")

    def save(self) -> None:
        name = self.loaded()
        if name is None:
            self.save_as()
            return
        self.notify(self.write(name, False), f"Saved {self.label} '{name}'", f"{self.label} '{name}' could not be saved")

    def save_as(self) -> None:
        label, loaded = self.label, self.loaded()
        with self.slot, ui.dialog() as dialog, ui.card().classes("min-w-[300px]"):
            ui.label(f"Save {label} as").classes("text-lg font-bold")
            name_input = ui.input(label=f"{label} name", value=loaded or "").props("dense outlined autofocus")
            default_box = ui.checkbox("Set as default", value=loaded is not None and loaded == self.default()) \
                if self.default() is not None else None

            def done() -> None:
                name = (name_input.value or "").strip()
                try:
                    ok = self.write(name, default_box is not None and bool(default_box.value))
                except ValueError:
                    ui.notify("Invalid name: empty, a slash or a leading dot", type="negative")
                    return
                self.notify(ok, f"Saved {label} '{name}'", f"{label} '{name}' could not be saved")
                if ok:
                    dialog.close()

            with ui.row().classes("w-full justify-end gap-2"):
                dialog_button("Cancel", dialog.close)
                dialog_button("Save", done)
            name_input.on("keydown.enter", lambda _: done())
        dialog.open()

    def set_default(self) -> None:
        self.make_default()
        ui.notify(f"{self.label} '{self.loaded()}' loads on the next start", type="positive")

    def delete(self, name: str) -> None:
        def gone() -> None:
            self.remove(name)
            ui.notify(f"Deleted {self.label} '{name}'", type="info")

        with self.slot:
            confirm(f"Delete {self.label} '{name}'?", "Delete")(gone)

    # -- the menu ------------------------------------------------------------------

    def named(self, text: str, name: str | None) -> None:
        """*text*, grey, amber when it names the loaded file while its values differ; the star at its upper right when
        *name* is the default."""
        changed: bool = self.changed() and name is not None and name == self.loaded()
        with ui.element("span").classes("poser-file-name" + (" poser-file-changed" if changed else "")):
            ui.label(text)
            if name is not None and name == self.default():
                ui.icon("star_outline").classes("poser-default-star")

    def menu(self) -> ui.menu:
        """The menu, in the current slot, filled from the names as they are each time it opens."""
        menu = ui.menu().classes("poser-file-menu")

        def run(action: Callable[[], None]) -> None:
            """Close the menu, then act."""
            menu.close()
            action()

        def fill() -> None:
            menu.clear()
            with menu:
                self.items(run)

        menu.on("before-show", lambda _: fill())
        return menu

    def items(self, run: Callable[[Callable[[], None]], None]) -> None:
        """The menu's items, in the current slot; *run* closes the menus, then acts."""
        ui.label(self.heading).classes("poser-file-menu-heading")
        loaded, default = self.loaded(), self.default()
        for name in self.names():
            with ui.menu_item(on_click=lambda _, name=name: run(lambda: self.pick(name)), auto_close=False).props(
                    "dense"):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.icon("check").classes("poser-file-check" + ("" if name == loaded else " invisible"))
                    with ui.element("div").classes("flex-1 min-w-0"):
                        self.named(name, name)
                    if name != default:
                        ui.icon("o_delete").classes("poser-file-delete").on(
                            "click.stop", lambda _, name=name: run(lambda: self.delete(name)))
        ui.separator()
        for icon, caption, action in (("o_save", "Save", self.save), ("o_save_as", "Save as…", self.save_as)):
            with ui.menu_item(on_click=lambda _, action=action: run(action), auto_close=False).props("dense"):
                with ui.row().classes("items-center no-wrap gap-2"):
                    ui.icon(icon).classes("poser-file-command-icon")
                    ui.label(caption)
        if default is None:
            return
        ui.separator()
        item = ui.menu_item("Set as default", on_click=lambda _: run(self.set_default), auto_close=False).props("dense")
        if loaded is None:
            item.props("disable")
