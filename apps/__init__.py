import importlib
from pathlib import Path
from typing import Protocol

from modules.window import Render

# Every folder with a main.py is an app. Only the names are found here; an app is imported when it
# is loaded, so starting one never imports the others or their dependencies.
APP_NAMES: list[str] = sorted(p.name for p in Path(__file__).parent.iterdir()
                              if p.is_dir() and (p / "main.py").exists())


class App(Protocol):
    """An app as the launcher runs it: made, started, its window loop run on the main thread, then stopped."""

    def __init__(self, simulation: bool, interface: bool, args: list[str]) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...

    @property
    def render(self) -> Render: ...


def load_app(name: str) -> type[App]:
    """Import the app `name`'s main module and return its `*Main` class."""
    module = importlib.import_module(f"apps.{name}.main")
    class_name = next(k for k in vars(module) if k.endswith("Main"))
    return getattr(module, class_name)
