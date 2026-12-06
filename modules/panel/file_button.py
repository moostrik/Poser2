"""The file button in the header: every part's settings files in one textbook File menu."""

from __future__ import annotations

from typing import Callable

from nicegui import ui
from nicegui.slot import Slot

from .controls import generate_label
from .dialog import ActionRole, confirm, dialog_button
from .settings_file import Ask, SettingsFile
from .state import PanelState


class PartActions:
    """What a part's menu does to its file, with the notices and the dialogs, which open in *slot*: the button's, not
    the menu's, which is gone once an item is picked."""

    def __init__(self, file: SettingsFile, slot: Slot) -> None:
        self.file = file
        self.slot = slot
        self.label: str = generate_label(file.part)
        with slot:
            self.discard: Ask = confirm("Discard changes?", "Discard")

    def notify(self, ok: bool, done: str, failed: str) -> None:
        ui.notify(done if ok else failed, type="positive" if ok else "negative")

    def pick(self, name: str) -> None:
        self.file.pick(name, self.discard, lambda ok: self.notify(
            ok, f"Loaded {self.label} '{name}'", f"{self.label} '{name}' could not be loaded"))

    def save(self) -> None:
        name = self.file.name
        if name is None:
            self.save_as()
            return
        self.notify(self.file.save(), f"Saved {self.label} '{name}'", f"{self.label} '{name}' could not be saved")

    def save_as(self) -> None:
        file, label = self.file, self.label
        with self.slot, ui.dialog() as dialog, ui.card().classes("min-w-[300px]"):
            ui.label(f"Save {label} as").classes("text-lg font-bold")
            name_input = ui.input(label=f"{label} name", value=file.name or "").props("dense outlined autofocus")
            default_box = ui.checkbox("Set as default", value=file.name is not None and file.name == file.default())

            def done() -> None:
                name = (name_input.value or "").strip()
                try:
                    ok = file.save_as(name, bool(default_box.value))
                except ValueError:
                    ui.notify("Invalid name: empty, a slash or a leading dot", type="negative")
                    return
                self.notify(ok, f"Saved {label} '{name}'", f"{label} '{name}' could not be saved")
                if ok:
                    dialog.close()

            with ui.row().classes("w-full justify-end gap-2"):
                dialog_button("Cancel", dialog.close)
                dialog_button("Save", done, ActionRole.MAIN)
            name_input.on("keydown.enter", lambda _: done())
        dialog.open()

    def revert(self) -> None:
        name = self.file.name
        self.file.revert(self.discard, lambda ok: self.notify(
            ok, f"Reverted {self.label} to '{name}'", f"{self.label} '{name}' could not be loaded"))

    def set_default(self) -> None:
        self.file.set_default()
        ui.notify(f"{self.label} '{self.file.name}' loads on the next start", type="positive")

    def delete(self, name: str) -> None:
        def gone() -> None:
            self.file.delete(name)
            ui.notify(f"Deleted {self.label} '{name}'", type="info")

        with self.slot:
            confirm(f"Delete {self.label} '{name}'?", "Delete")(gone)


def file_button(files: list[SettingsFile], state: PanelState) -> ui.button:
    """The file button, in the current slot: a folder icon, amber while any part's values differ from its file; its
    tooltip names each part's loaded file. Its menu has a row per part, the setup first, naming the part and its loaded
    file, amber while unsaved, each opening the part's menu; with the setup alone the menu is the setup's. It opens with
    the menu of the part used last already open, kept in *state*.

    A part's menu: a grey "Files" heading over its files, the loaded one checked, a pick loads it, a red delete icon at
    a row's right deletes it after a question, but on the default file's; then Save, Save as… and Revert; then Set as
    default. Save as's "Set as default" box makes the new file the default too, ticked at first when the loaded file is
    the default. The default file's name carries a small outlined star at its upper right, in the name's color."""
    slot = ui.context.slot
    actions: dict[str, PartActions] = {file.part: PartActions(file, slot) for file in files}
    submenus: dict[str, ui.menu] = {}

    with ui.button(color=None).props("dense flat no-caps :ripple=false").classes(
            "poser-icon-button poser-file-button min-w-0") as button:
        ui.icon("o_folder")
        tooltip = ui.tooltip()
        menu = ui.menu().classes("poser-file-menu")

    def run(action: Callable[[], None]) -> None:
        """Close every menu, then act."""
        menu.close()
        action()

    def named(text: str, file: SettingsFile, name: str | None) -> None:
        """*text*, grey, amber when it names the loaded file while its values differ; the star at its upper right when
        *name* is the default file."""
        changed: bool = file.changed and name is not None and name == file.name
        with ui.element("span").classes("poser-file-name" + (" poser-file-changed" if changed else "")):
            ui.label(text)
            if name is not None and name == file.default():
                ui.icon("star_outline").classes("poser-default-star")

    def part_menu(file: SettingsFile) -> None:
        """The part's menu, in the current slot."""
        act = actions[file.part]
        ui.label("Files").classes("poser-file-menu-heading")
        default: str = file.default()
        for name in file.names():
            with ui.menu_item(on_click=lambda _, name=name: run(lambda: act.pick(name)), auto_close=False).props(
                    "dense"):
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.icon("check").classes("poser-file-check" + ("" if name == file.name else " invisible"))
                    with ui.element("div").classes("flex-1 min-w-0"):
                        named(name, file, name)
                    if name != default:
                        ui.icon("o_delete").classes("poser-file-delete").on(
                            "click.stop", lambda _, name=name: run(lambda: act.delete(name)))
        ui.separator()
        for icon, caption, action, enabled in (("o_save", "Save", act.save, True),
                                               ("o_save_as", "Save as…", act.save_as, True),
                                               ("o_restore", "Revert", act.revert, file.name is not None)):
            with ui.menu_item(on_click=lambda _, action=action: run(action), auto_close=False).props(
                    "dense" + ("" if enabled else " disable")):
                with ui.row().classes("items-center no-wrap gap-2"):
                    ui.icon(icon).classes("poser-file-command-icon")
                    ui.label(caption)
        ui.separator()
        item = ui.menu_item("Set as default", on_click=lambda _: run(act.set_default), auto_close=False).props("dense")
        if file.name is None:
            item.props("disable")

    def fill() -> None:
        """The menu, from the files as they are now."""
        menu.clear()
        submenus.clear()
        with menu:
            if len(files) == 1:
                part_menu(files[0])
                return
            for file in files:
                with ui.menu_item(auto_close=False).props("dense"):
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        with ui.element("div").classes("flex-1 min-w-0"):
                            named(f"{generate_label(file.part)} · {file.name or '—'}", file, file.name)
                        ui.icon("chevron_right")
                    with ui.menu().props('anchor="top end" self="top start"').classes("poser-file-menu") as submenu:
                        part_menu(file)
                    submenu.on("show", lambda _, part=file.part: state.set_file_part(part))
                    submenus[file.part] = submenu

    def open_last() -> None:
        part: str | None = state.file_part([file.part for file in files])
        if part is not None and part in submenus:
            submenus[part].open()

    menu.on("before-show", lambda _: fill())
    menu.on("show", lambda _: open_last())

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
