"""The settings store: the setup's named files and each tab's with files of its own, in an app's settings folder, and
the presets of the groups that take them, beside it."""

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
SETUP = "setup"


class SettingsStore:
    """An app's settings folder: `<folder>/<part>/<name>.json` for the setup and for each tab with files (a child of
    the setup declared `Group(..., files=True)`), and `.default.json`, which names each part's default file; a part it
    does not name starts on `fallback_name`.

    A tab's file holds that tab; the setup's file holds the root without the tabs with files.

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

    @staticmethod
    def tabs(root: BaseSettings) -> list[str]:
        """The setup's children with files of their own, in order."""
        setup = root.children.get(SETUP)
        if setup is None:
            return []
        return [name for name in setup.children if _has_files(setup, name)]

    @classmethod
    def parts(cls, root: BaseSettings) -> list[str]:
        """The parts with files: the setup, then each tab with files."""
        return [SETUP, *cls.tabs(root)]

    @staticmethod
    def validate_tree(root: BaseSettings) -> None:
        """Raise ``ValueError`` for `files` on a group that is no child of the setup."""

        def walk(settings: BaseSettings, path: str, tabs_here: bool) -> None:
            for name, child in settings.children.items():
                child_path = f"{path}.{name}" if path else name
                if _has_files(settings, name) and not tabs_here:
                    raise ValueError(f"Settings group '{child_path}' has files but is no child of the setup")
                walk(child, child_path, settings is root and name == SETUP)

        walk(root, "", False)

    def path(self, part: str, name: str) -> Path:
        """The file of part *part* named *name*."""
        return self.folder / part / f"{name}{SUFFIX}"

    def scan(self, part: str) -> list[str]:
        """The names of part *part*'s files, sorted."""
        return _names(self.folder / part)

    def delete(self, part: str, name: str) -> None:
        self.validate_name(name)
        self.path(part, name).unlink(missing_ok=True)

    # -- the default files ---------------------------------------------------------

    def _default_names(self) -> dict[str, str]:
        try:
            data = json.loads((self.folder / DEFAULT_FILE).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return {k: v for k, v in data.items() if isinstance(v, str)} if isinstance(data, dict) else {}

    def default(self, part: str) -> str:
        """The name of part *part*'s default file."""
        return self._default_names().get(part) or self.fallback_name

    def set_default(self, part: str, name: str) -> None:
        """Make *name* part *part*'s default file."""
        self.validate_name(name)
        names = self._default_names()
        names[part] = name
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / DEFAULT_FILE).write_text(json.dumps(names, indent=2), encoding="utf-8")

    # -- load and save -------------------------------------------------------------

    def load(self, root: BaseSettings, part: str, name: str) -> bool:
        """Load part *part*'s file *name* into *root*; whether it was there and readable."""
        path = self.path(part, name)
        data = _read(path)
        if data is None:
            return False
        root.update_from_dict(data if part == SETUP else {SETUP: {part: data}})
        logger.info("Loaded settings: %s", path)
        return True

    def save(self, root: BaseSettings, part: str, name: str) -> None:
        """Write part *part* of *root* to its file *name*, atomically."""
        self.validate_name(name)
        tree = root.to_dict()
        if part == SETUP:
            tabs = self.tabs(root)
            data = dict(tree)
            if SETUP in data:
                data[SETUP] = {key: value for key, value in data[SETUP].items() if key not in tabs}
        else:
            data = tree[SETUP][part]
        _write(self.path(part, name), data)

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

    def load_default_files(self, root: BaseSettings) -> None:
        """Load each part's default file, the setup's first. A part without its file keeps its defaults, logged; the
        panel's Save then writes it. Raises ``ValueError`` for `files` on a group that is no child of the setup."""
        self.validate_tree(root)
        for part in self.parts(root):
            name = self.default(part)
            if not self.load(root, part, name):
                logger.warning("No %s file '%s': %s starts on its defaults", part, name, part)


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


def _has_files(owner: BaseSettings, name: str) -> bool:
    group = getattr(type(owner), name, None)
    return isinstance(group, Group) and group.files
