"""Guard test for the apps' stages in chain order (`apps/<app>/stages.py`): every stage an app makes that can drop is in
them, and nothing else is.

Reads the source with `ast`, from the app's `main.py` along its imports, a name imported from a package followed to the
file that defines it, so it runs in either venv; a class counts once a file of the app calls it or inherits it. A stage's name is the first argument of a `DropWarning` or a `Stage`,
or the second of a model worker's `__init__`; of an f-string, its start."""

import ast
import unittest
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKERS: tuple[str, ...] = ('ModelWorker', 'ScheduledWorker')     # the base classes of a model on a worker thread
APPS: tuple[str, ...] = ('deep_flow', 'low_flow', 'hd_trio', 'white_space', 'smile')


def module_file(name: str) -> Path | None:
    path: Path = ROOT.joinpath(*name.split('.'))
    for file in (path.with_suffix('.py'), path / '__init__.py'):
        if file.is_file():
            return file
    return None


@cache
def parse(file: Path) -> ast.Module:
    return ast.parse(file.read_text(encoding='utf-8'), filename=str(file))


def from_module(file: Path, node: ast.ImportFrom) -> str:
    """The module an import takes its names from, a relative one by its full name."""
    if not node.level:
        return node.module or ''
    package: list[str] = list(file.relative_to(ROOT).parent.parts)
    return '.'.join(package[:len(package) - node.level + 1] + ([node.module] if node.module else []))


def defining_files(module: str, name: str) -> list[Path]:
    """The files that `name`, imported from `module`, comes from."""
    submodule: Path | None = module_file(f'{module}.{name}')
    if submodule is not None:
        return [submodule]
    file: Path | None = module_file(module)
    if file is None:
        return []
    if file.name == '__init__.py':
        for node in parse(file).body:
            if isinstance(node, ast.ImportFrom) and any((alias.asname or alias.name) == name for alias in node.names):
                original: str = next(alias.name for alias in node.names if (alias.asname or alias.name) == name)
                return defining_files(from_module(file, node), original)
    return [file]


def app_files(app: str) -> set[Path]:
    """The app's `main.py` and every file of the repo it imports, directly or not."""
    waiting: list[Path] = [ROOT / 'apps' / app / 'main.py']
    files: set[Path] = set()
    while waiting:
        file: Path = waiting.pop()
        if file in files:
            continue
        files.add(file)
        for node in ast.walk(parse(file)):
            if isinstance(node, ast.ImportFrom):
                module: str = from_module(file, node)
                if module.split('.')[0] in ('apps', 'modules'):
                    for alias in node.names:
                        waiting.extend(defining_files(module, alias.name))
    return files


def text_of(node: ast.expr, tree: ast.Module) -> tuple[str, bool] | None:
    """The stage name an argument gives, and whether only its start; None for a name that comes from elsewhere."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, False
    if isinstance(node, ast.JoinedStr):
        first: ast.expr = node.values[0]
        return (str(first.value), True) if isinstance(first, ast.Constant) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'strip':
        return text_of(node.func.value, tree)
    if isinstance(node, (ast.Name, ast.Attribute)):
        wanted: str = ast.unparse(node)
        for each in ast.walk(tree):
            if isinstance(each, ast.AnnAssign) and each.value is not None and ast.unparse(each.target) == wanted \
                    and not isinstance(each.value, ast.Name):
                return text_of(each.value, tree)
    return None


@cache
def classes_made(file: Path) -> set[str]:
    """The names a file calls or inherits from, the last part of a dotted one."""
    made: set[str] = set()
    for node in ast.walk(parse(file)):
        made_here: list[ast.expr] = [node.func] if isinstance(node, ast.Call) else node.bases if isinstance(node, ast.ClassDef) else []
        for each in made_here:
            if isinstance(each, ast.Subscript):
                each = each.value
            made.add(each.attr if isinstance(each, ast.Attribute) else ast.unparse(each))
    return made


@cache
def stage_names(file: Path, name: str) -> set[tuple[str, bool]]:
    """The stages the file's class `name` makes: each name, and whether it is only its start."""
    tree: ast.Module = parse(file)
    owner: ast.ClassDef = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    names: set[tuple[str, bool]] = set()
    workers: bool = any(ast.unparse(base).startswith(WORKERS) for base in owner.bases)
    for node in ast.walk(owner):
        if not isinstance(node, ast.Call):
            continue
        called: str = ast.unparse(node.func)
        argument: ast.expr | None = None
        if called in ('DropWarning', 'Stage') and node.args:
            argument = node.args[0]
        elif workers and called == 'super().__init__' and len(node.args) == 2:
            argument = node.args[1]
        elif called in tuple(f'{worker}.__init__' for worker in WORKERS):
            argument = node.args[2]
        found: tuple[str, bool] | None = text_of(argument, tree) if argument is not None else None
        if found is not None:
            names.add(found)
    return names


def stages_of(app: str) -> tuple[str, ...]:
    for node in parse(ROOT / 'apps' / app / 'stages.py').body:
        if isinstance(node, ast.AnnAssign) and ast.unparse(node.target) == 'STAGES' and node.value is not None:
            return ast.literal_eval(node.value)
    raise AssertionError(f'{app} has no STAGES')


class TestStages(unittest.TestCase):

    def test_every_stage_an_app_makes_is_in_its_order(self) -> None:
        for app in APPS:
            stages: tuple[str, ...] = stages_of(app)
            files: set[Path] = app_files(app)
            called: set[str] = {name for file in files for name in classes_made(file)}
            made: set[tuple[str, bool]] = {name for file in files for node in parse(file).body
                                           if isinstance(node, ast.ClassDef) and node.name in called for name in stage_names(file, node.name)}
            with self.subTest(app=app):
                self.assertTrue(made)
                missing = sorted(name for name, start in made
                                 if not any(name.startswith(stage) or start and stage.startswith(name) for stage in stages))
                self.assertEqual(missing, [], f'{app}: not in STAGES')
                unknown = [stage for stage in stages
                           if not any(name.startswith(stage) or start and stage.startswith(name) for name, start in made)]
                self.assertEqual(unknown, [], f'{app}: in STAGES, but made nowhere')

    def test_no_stage_is_there_twice(self) -> None:
        for app in APPS:
            stages: tuple[str, ...] = stages_of(app)
            self.assertEqual(len(stages), len(set(stages)), app)


if __name__ == '__main__':
    unittest.main()
