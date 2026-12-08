"""Marks — the unsaved marks of one client: amber on what holds a value that differs from its loaded settings file
(PANEL.md, The unsaved marks)."""

from __future__ import annotations

from nicegui import ui

from modules.settings import BaseSettings, mirror

from .settings_file import SettingsFile

UNSAVED: str = "poser-unsaved"      # the class that marks an element (panel.css)


class Marks:
    """The elements that show where values differ from their files: each one takes its settings path from the tree
    (`mirror.walk`), a field's ``"<instance path>.<field>"``, and is marked while a changed path is it or lies under
    it; a tab is marked too while its part has no file loaded. The files' changes refresh the marks; an element that
    is gone leaves them. *root* is the mirror the page is built from."""

    def __init__(self, root: BaseSettings, files: dict[str, SettingsFile]) -> None:
        self.root: BaseSettings = root
        self.files: dict[str, SettingsFile] = files
        self._paths: dict[int, tuple[str, BaseSettings]] = {}     # id → (path, the instance, as ids are reused)
        self._walk()
        self._marks: list[tuple[ui.element, str, SettingsFile | None]] = []
        self._changed: set[str] = set()     # every changed path and every path above one
        for file in files.values():
            file.on_change.add_callback(self.refresh)
        self._take()

    def path(self, settings: BaseSettings, name: str | None = None) -> str:
        """The path of *settings* in the tree, or of its field *name*; a group list's new child is found by walking
        the tree again."""
        held: tuple[str, BaseSettings] | None = self._paths.get(id(settings))
        if held is None or held[1] is not settings:
            self._walk()
        path: str = self._paths[id(settings)][0]
        return path if name is None else f"{path}.{name}" if path else name

    def _walk(self) -> None:
        self._paths = {id(settings): (path, settings) for path, settings in mirror.walk(self.root)}

    def add(self, element: ui.element, settings: BaseSettings, name: str | None = None) -> None:
        """Mark *element* while a changed path is *settings*' (its field *name*'s) or lies under it."""
        self._add(element, self.path(settings, name), None)

    def add_tab(self, element: ui.element, path: str, file: SettingsFile | None) -> None:
        """Mark tab *element* while a changed path lies under *path*, or while its part's *file* has no file loaded."""
        self._add(element, path, file)

    def _add(self, element: ui.element, path: str, file: SettingsFile | None) -> None:
        self._marks.append((element, path, file))
        self._show(element, path, file)

    def refresh(self) -> None:
        """A file's changed paths or its name changed: every mark follows."""
        self._take()
        self._marks = [mark for mark in self._marks if not mark[0].is_deleted]
        for element, path, file in self._marks:
            self._show(element, path, file)

    def unbind(self) -> None:
        for file in self.files.values():
            file.on_change.remove_callback(self.refresh)

    def _take(self) -> None:
        self._changed = set()
        for file in self.files.values():
            for path in file.paths:
                parts: list[str] = path.split(".")
                self._changed.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))

    def _show(self, element: ui.element, path: str, file: SettingsFile | None) -> None:
        marked: bool = path in self._changed or (file is not None and file.name is None)
        element.classes(add=UNSAVED) if marked else element.classes(remove=UNSAVED)
