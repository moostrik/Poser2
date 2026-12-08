"""Converts each app's settings folder from a file per part to one settings file of the whole tree.

A part was the setup or a tab with files of its own (`<folder>/<part>/<name>.json`, a tab's file holding that tab).
Each setup file becomes `<folder>/<name>.json` with the tabs joined in: the default setup file takes each tab's
default file, so the app starts as it did; another setup file takes the tab's file of its own name, else the tab's
default. Every flow and viewports file also becomes a preset of its class (`<folder>/../presets/<class>/<name>.json`).
`.default.json` then names the setup's default, and the part folders go. Of an app already converted only an old
`.default.json` is rewritten: `.default.json` is each machine's own, so after a pull the script runs there too. Then the viewports move from the setup
into the render (`setup.render.viewports`) in every settings file that has them in the setup.

    python scripts/settings_files.py
"""

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FALLBACK_NAME: dict[str, str] = {'deep_flow': 'settings', 'low_flow': 'settings', 'hd_trio': 'studio',
                                 'white_space': 'studio', 'smile': 'Smile'}
PRESET_CLASS: dict[str, str] = {'flow': 'FlowSettings', 'viewports': 'ViewportsSettings'}
SETUP = 'setup'
DEFAULT_FILE = '.default.json'


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def names(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.glob('*.json') if not p.name.startswith('.'))


def convert(app: str) -> None:
    folder = ROOT / 'apps' / app / 'data' / 'settings'
    fallback: str = FALLBACK_NAME[app]
    pointer = folder / DEFAULT_FILE
    defaults: dict[str, str] = read(pointer) if pointer.exists() else {}
    if not (folder / SETUP).is_dir():
        if SETUP in defaults:       # the files came converted (a pull), this machine's pointer did not
            write(pointer, {'default': defaults[SETUP]})
            print(f'{app}: default {defaults[SETUP]}')
        else:
            print(f'{app}: already one settings file per name')
        return
    tabs: list[str] = sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name != SETUP)
    default_setup: str = defaults.get(SETUP, fallback)
    for name in names(folder / SETUP):
        tree: dict[str, Any] = read(folder / SETUP / f'{name}.json')
        for tab in tabs:
            tab_default = folder / tab / f'{defaults.get(tab, fallback)}.json'
            own = folder / tab / f'{name}.json'
            source = tab_default if name == default_setup or not own.exists() else own
            if source.exists():
                tree.setdefault(SETUP, {})[tab] = read(source)
                print(f'{app}: {name} takes {tab}/{source.stem}')
        write(folder / f'{name}.json', tree)
    for tab in tabs:
        cls: str | None = PRESET_CLASS.get(tab)
        if cls is None:
            raise SystemExit(f'{app}: no preset class for the tab {tab}')
        presets = folder.parent / 'presets' / cls
        presets.mkdir(parents=True, exist_ok=True)
        for name in names(folder / tab):
            shutil.copyfile(folder / tab / f'{name}.json', presets / f'{name}.json')
    write(pointer, {'default': default_setup})
    for part in [SETUP, *tabs]:
        shutil.rmtree(folder / part)
    print(f'{app}: default {default_setup}')


def move_viewports(app: str) -> None:
    """The viewports from the setup into the render, in every settings file that has them in the setup."""
    for path in sorted((ROOT / 'apps' / app / 'data' / 'settings').glob('*.json')):
        if path.name.startswith('.'):
            continue
        tree: dict[str, Any] = read(path)
        setup: dict[str, Any] = tree.get(SETUP, {})
        if 'viewports' in setup:
            setup.setdefault('render', {})['viewports'] = setup.pop('viewports')
            write(path, tree)
            print(f'{app}: {path.stem} has its viewports in the render')


def main() -> None:
    for app in FALLBACK_NAME:
        convert(app)
        move_viewports(app)


if __name__ == '__main__':
    main()
