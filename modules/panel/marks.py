"""Marks — the unsaved marks of one client: amber on what holds a value that differs from the loaded settings file
(PANEL.md, The unsaved marks)."""

from __future__ import annotations

from nicegui import ui

from modules.settings import BaseSettings, mirror

from .settings_file import SettingsFile

UNSAVED: str = "poser-unsaved"      # the class that marks an element (panel.css)


class Marks:
    """The elements that show where values differ from the settings file: each one takes its settings path from the
    tree (`mirror.walk`), a field's ``"<instance path>.<field>"``, and is marked while a changed path is it or lies
    under it. The file's changes refresh the marks; an element that is gone leaves them. *root* is the mirror the page
    is built from; without a *file* nothing is marked."""

    def __init__(self, root: BaseSettings, file: SettingsFile | None) -> None:
        self.root: BaseSettings = root
        self.file: SettingsFile | None = file
        self._paths: dict[int, tuple[str, BaseSettings]] = {}     # id → (path, the instance, as ids are reused)
        self._walk()
        self._marks: list[tuple[ui.element, str]] = []
        self._changed: set[str] = set()     # every changed path and every path above one
        if file is not None:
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
        self.add_path(element, self.path(settings, name))

    def add_path(self, element: ui.element, path: str) -> None:
        """Mark *element*, a tab, while a changed path is *path* or lies under it."""
        self._marks.append((element, path))
        self._show(element, path)

    def refresh(self) -> None:
        """The file's changed paths or its name changed: every mark follows."""
        self._take()
        self._marks = [mark for mark in self._marks if not mark[0].is_deleted]
        for element, path in self._marks:
            self._show(element, path)

    def unbind(self) -> None:
        if self.file is not None:
            self.file.on_change.remove_callback(self.refresh)

    def _take(self) -> None:
        self._changed = set()
        for path in self.file.paths if self.file is not None else ():
            names: list[str] = path.split(".")
            self._changed.update(".".join(names[:end]) for end in range(1, len(names) + 1))

    def _show(self, element: ui.element, path: str) -> None:
        element.classes(add=UNSAVED) if path in self._changed else element.classes(remove=UNSAVED)
