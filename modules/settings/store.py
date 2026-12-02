"""The settings store: the setup's named files and each tab's with files of its own, in an app's settings folder."""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from .base_settings import BaseSettings
from .group import Group

logger = logging.getLogger(__name__)

SUFFIX = ".json"
STARTUP_FILE = ".startup.json"
SETUP = "setup"


class SettingsStore:
    """An app's settings folder: `<folder>/<part>/<name>.json` for the setup and for each tab with files (a child of
    the setup declared `Group(..., files=True)`), and `.startup.json`, which names each part's startup file; a part it
    does not name starts on `default_startup`.

    A tab's file holds that tab; the setup's file holds the root without the tabs with files."""

    def __init__(self, folder: Path | str, default_startup: str = "studio") -> None:
        self.folder: Path = Path(folder)
        self.default_startup: str = default_startup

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
        folder = self.folder / part
        if not folder.is_dir():
            return []
        return sorted(p.name.removesuffix(SUFFIX) for p in folder.glob(f"*{SUFFIX}") if not p.name.startswith("."))

    def delete(self, part: str, name: str) -> None:
        self.validate_name(name)
        self.path(part, name).unlink(missing_ok=True)

    # -- startup -------------------------------------------------------------------

    def _startup_names(self) -> dict[str, str]:
        try:
            data = json.loads((self.folder / STARTUP_FILE).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return {k: v for k, v in data.items() if isinstance(v, str)} if isinstance(data, dict) else {}

    def startup(self, part: str) -> str:
        """The name of part *part*'s startup file."""
        return self._startup_names().get(part) or self.default_startup

    def set_startup(self, part: str, name: str) -> None:
        """Make *name* part *part*'s startup file."""
        self.validate_name(name)
        names = self._startup_names()
        names[part] = name
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / STARTUP_FILE).write_text(json.dumps(names, indent=2), encoding="utf-8")

    # -- load and save -------------------------------------------------------------

    def load(self, root: BaseSettings, part: str, name: str) -> bool:
        """Load part *part*'s file *name* into *root*; whether it was there and readable."""
        path = self.path(part, name)
        if not path.exists():
            logger.warning("Settings file not found: %s", path)
            return False
        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Settings file unreadable: %s", path)
            return False
        if not isinstance(data, dict):
            logger.warning("Settings file holds no JSON object: %s", path)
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
        path = self.path(part, name)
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

    def load_startup(self, root: BaseSettings) -> None:
        """Load each part's startup file, the setup's first. A part without its file keeps its defaults, logged; the
        panel's Save then writes it. Raises ``ValueError`` for `files` on a group that is no child of the setup."""
        self.validate_tree(root)
        for part in self.parts(root):
            name = self.startup(part)
            if not self.load(root, part, name):
                logger.warning("No %s file '%s': %s starts on its defaults", part, name, part)


def _has_files(owner: BaseSettings, name: str) -> bool:
    group = getattr(type(owner), name, None)
    return isinstance(group, Group) and group.files
