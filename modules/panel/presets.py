"""The presets of the groups that take them, as the panel holds them (PANEL.md, Settings files)."""

from __future__ import annotations

from modules.settings import BaseSettings, SettingsStore, mirror
from modules.utils import Broadcast

from .settings_file import SettingsLink


class Presets:
    """The presets of the groups declared `Group(..., presets=True)`, shared by every client: per group path (as
    `mirror.walk` gives it) the preset last loaded or saved there in this panel session, which its menu checks and Save
    writes to; not saved. The presets themselves (the list, a delete) are the panel's `SettingsStore`; a load and a save
    go to the app over *link*. *root* is the panel's mirror of the tree."""

    def __init__(self, link: SettingsLink, store: SettingsStore, root: BaseSettings) -> None:
        self.link = link
        self.store = store
        self.root = root
        self.on_change: Broadcast[[]] = Broadcast(name="presets")
        self._checked: dict[str, str] = {}

    def settings_class(self, path: str) -> str:
        """The name of the settings class of the group at *path*, under which its presets are kept."""
        return type(mirror.find(self.root, path)).__name__

    def names(self, path: str) -> list[str]:
        """The presets of the group at *path*'s class, sorted."""
        return self.store.presets(self.settings_class(path))

    def checked(self, path: str) -> str | None:
        """The preset last loaded or saved at *path*; None when none is."""
        return self._checked.get(path)

    def load(self, path: str, name: str) -> bool:
        """Load preset *name* into the group at *path* in the app; whether it worked. The values arrive with the next
        link tick."""
        if not self.link.load_preset(path, name):
            return False
        self._check(path, name)
        return True

    def save(self, path: str, name: str) -> bool:
        """Write the group at *path*'s values in the app to preset *name*, which is then checked there; whether it
        worked. Raises ``ValueError`` for a name the store refuses."""
        self.store.validate_name(name)
        if not self.link.save_preset(path, name):
            return False
        self._check(path, name)
        return True

    def delete(self, path: str, name: str) -> None:
        """Delete preset *name* of the group at *path*'s class; no group of the class has it checked then."""
        cls: str = self.settings_class(path)
        self.store.delete_preset(cls, name)
        for other, checked in list(self._checked.items()):
            if checked == name and self.settings_class(other) == cls:
                del self._checked[other]
        self.on_change()

    def _check(self, path: str, name: str) -> None:
        self._checked[path] = name
        self.on_change()
