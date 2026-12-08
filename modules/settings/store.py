"""The settings store: an app's settings files, each of the whole tree, and the presets of the groups that take them,
beside them."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from .base_settings import BaseSettings
from .group import Group
from .mirror import find

logger = logging.getLogger(__name__)

SUFFIX = ".json"
DEFAULT_FILE = ".default.json"


class SettingsStore:
    """An app's settings folder: `<folder>/<name>.json`, each a settings file of the whole tree, and `.default.json`,
    which names the default file; without it the default is `fallback_name`.

    A group declared `Group(..., presets=True)` takes presets: `<folder>/../presets/<SettingsClass>/<name>.json`, its
    values, loaded into any group of its class. A preset has no default."""

    def __init__(self, folder: Path | str, fallback_name: str = "studio") -> None:
        self.folder: Path = Path(folder)
        self.presets_folder: Path = self.folder.parent / "presets"
        self.fallback_name: str = fallback_name

    # -- names and paths -----------------------------------------------------------

    @staticmethod
    def validate_name(name: str) -> None:
        """Raise ``ValueError`` for a name that is empty, holds a path separator or starts with '.'."""
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise ValueError(f"Invalid settings file name: {name!r}")

    def path(self, name: str) -> Path:
        """The settings file named *name*."""
        return self.folder / f"{name}{SUFFIX}"

    def scan(self) -> list[str]:
        """The names of the settings files, sorted."""
        return _names(self.folder)

    def delete(self, name: str) -> None:
        self.validate_name(name)
        self.path(name).unlink(missing_ok=True)

    # -- the default file ----------------------------------------------------------

    def default(self) -> str:
        """The name of the default file."""
        try:
            data: Any = json.loads((self.folder / DEFAULT_FILE).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return self.fallback_name
        name = data.get("default") if isinstance(data, dict) else None
        return name if isinstance(name, str) and name else self.fallback_name

    def set_default(self, name: str) -> None:
        """Make *name* the default file."""
        self.validate_name(name)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / DEFAULT_FILE).write_text(json.dumps({"default": name}, indent=2), encoding="utf-8")

    # -- load and save -------------------------------------------------------------

    def load(self, root: BaseSettings, name: str) -> bool:
        """Load the settings file *name* into *root*; whether it was there and readable."""
        path = self.path(name)
        data = _read(path)
        if data is None:
            return False
        root.update_from_dict(data)
        logger.info("Loaded settings: %s", path)
        return True

    def save(self, root: BaseSettings, name: str) -> None:
        """Write *root* to the settings file *name*, atomically."""
        self.validate_name(name)
        _write(self.path(name), root.to_dict())

    # -- presets -------------------------------------------------------------------

    @staticmethod
    def takes_presets(root: BaseSettings, path: str) -> bool:
        """Whether *root* has a group at dotted *path* declared `Group(..., presets=True)`."""
        *parents, name = path.split(".")
        try:
            owner: BaseSettings = find(root, ".".join(parents))
        except KeyError:
            return False
        group = getattr(type(owner), name, None)
        return isinstance(group, Group) and group.presets and name in owner.children

    def preset_path(self, cls: str, name: str) -> Path:
        """The preset *name* of settings class *cls*."""
        return self.presets_folder / cls / f"{name}{SUFFIX}"

    def presets(self, cls: str) -> list[str]:
        """The names of settings class *cls*'s presets, sorted."""
        return _names(self.presets_folder / cls)

    def save_preset(self, root: BaseSettings, path: str, name: str) -> None:
        """Write the group at dotted *path* below *root* to its class's preset *name*, atomically; a value shared into
        it from outside the group is left out."""
        self.validate_name(name)
        group = find(root, path)
        _write(self.preset_path(type(group).__name__, name), group._to_dict(set(root._ids())))

    def load_preset(self, root: BaseSettings, path: str, name: str) -> bool:
        """Load its class's preset *name* into the group at dotted *path* below *root*; whether it was there and
        readable."""
        group = find(root, path)
        data = _read(self.preset_path(type(group).__name__, name))
        if data is None:
            return False
        group.update_from_dict(data)
        logger.info("Loaded preset %s into %s", name, path)
        return True

    def delete_preset(self, cls: str, name: str) -> None:
        self.validate_name(name)
        self.preset_path(cls, name).unlink(missing_ok=True)

    def load_default_file(self, root: BaseSettings) -> None:
        """Load the default file. Without it the tree keeps its defaults, logged; the panel's Save then writes it."""
        name = self.default()
        if not self.load(root, name):
            logger.warning("No settings file '%s': the settings start on their defaults", name)


def _names(folder: Path) -> list[str]:
    """The names of the files in *folder*, sorted."""
    if not folder.is_dir():
        return []
    return sorted(p.name.removesuffix(SUFFIX) for p in folder.glob(f"*{SUFFIX}") if not p.name.startswith("."))


def _read(path: Path) -> dict[str, Any] | None:
    """The JSON object in the file at *path*, or None, logged, when it is missing or holds none."""
    if not path.exists():
        logger.warning("Settings file not found: %s", path)
        return None
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("Settings file unreadable: %s", path)
        return None
    if not isinstance(data, dict):
        logger.warning("Settings file holds no JSON object: %s", path)
        return None
    return data


def _write(path: Path, data: dict[str, Any]) -> None:
    """Write *data* to the file at *path*, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
