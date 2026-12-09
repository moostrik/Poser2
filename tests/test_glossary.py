"""Guard test for the glossary (`.claude/rules/glossary.md`): no identifier in `modules/` or a
finished app, and no key or stored name in that app's settings files, uses a synonym a finished rename
replaced.

Reads the source with `tokenize` and checks NAME tokens only, so comments and strings may still
quote an old name. Tests are checked too; vendored code is skipped. Settings file keys are checked at
every depth, and so are string values that are identifiers (the enum names a settings file stores, such
as a layer playlist's entries); files starting with '.' are not settings files. Each entry is one
finished concept; add an entry when a rename lands, and add an app to `APPS` when it follows.
A package's own terms are banned in its code only: the flow's (its documents in `modules/flow`
and `.claude/rules/flow.md`) in the flow's code (`FLOW_BANNED`), an app's (smile's in
`.claude/rules/smile.md`) in that app (`APP_BANNED`).
"""

import json
import os
import re
import tokenize
import unittest
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPS = ['white_space', 'hd_trio', 'deep_flow', 'low_flow', 'smile']
ROOTS = [ROOT / 'modules'] + [ROOT / 'apps' / app for app in APPS]
SETTINGS_FILE_DIRS = [ROOT / 'apps' / app / 'data' / 'settings' for app in APPS]
SKIPPED_DIRS = {'__pycache__'}
# vendored code inside an app: SMILE's ComfyUI install and the ComfyUI nodes it ships
SKIPPED_PATHS = {ROOT / 'apps' / 'smile' / 'ComfyUI', ROOT / 'apps' / 'smile' / 'data' / 'comfy'}
# Stale settings file keys the settings tree no longer has: the loader ignores them, and they stay as saved.
STALE_SETTINGS_FILE_KEYS = {
    ('apps/deep_flow/data/settings/3D_rev2.json', 'render.fluid3d.visualisation'),
}

BANNED: list[tuple[str, str]] = [
    ('track_id, not tracklet_id / pose_id', r'tracklet_ids?$|^pose_ids?$'),
    # not 'time_stamped': the verb, as in a motion time stamped from the first frame
    ('timestamp, not time_stamp', r'time_stamps?(?![a-z])'),
    ('num_cams, not num_cameras', r'num_cameras'),
    ('max_players, not max_poses / num_tracks / num_players', r'max_poses|num_tracks|num_players'),
    ('AngleVelocity, not AngleVel', r'AngleVel(?!ocity)'),
    ('AngleSymmetry, not AngleSym', r'AngleSym(?!metry)'),
    ('Confidence, not Conf', r'Conf(?=[A-Z_]|$)'),
    ('Ema, not EMA', r'EMA'),
    ('center, not centre', r'[Cc]entre'),
    ('visualization, not visualisation', r'[Vv]isualis'),
    ('Foreground, not Frg', r'Frg|frg'),
    ('DenseFlow, not DFlow', r'DFlow|Dlow'),
    ('MotionTime, not MTime', r'MTime'),
    ('Temperature, not TEMP', r'TEMP_BRIDGE'),
    ('HasSequencerState, not HasSequence', r'^HasSequence$|SequenceStoreMixin'),
    # not a bare 'ip_address': that is the standard library's ipaddress.ip_address, which net_probe calls
    ('ip, not ip_address', r'ip_address(?:es|_)|_ip_address'),
    ('hwaccel, not hwdecode', r'hwdecode'),
    ('add/remove_<kind>_callback, not register/unregister_callback', r'^register_callback$|^unregister_callback$'),
    ('glyphs, not arrows (the monitor view)', r'arrow_spacing|ArrowSpacing|VelocityArrowField|process_arrows'),
    ('lowpass and bandpass, not the trail and change bridges', r'VelocityTrailBridge|VelocityChangeBridge'),
    ('Draw, not Renderer (a layer that owns no texture)', r'Renderer'),
    ('track, not stream / frame type (a recording)', r'ChunkStream|video_frame_types|expect_parts'),
    ('imu and sensor, not readings (a frame\'s and a recording\'s)', r'FrameReadings|READINGS_TRACK|readings_row|line_readings|recorded_readings'),
    # not 'newline': that is open()'s keyword, which smile's comfy models pass
    ('block, not row_label (the fields that belong together)', r'^row_label$'),
    ('player selector, not PerCamTracker / picker', r'PerCamTracker|[Pp]icker|PICKER'),
]

# the flow's terms (modules/flow's documents, .claude/rules/flow.md): banned in the flow's code only,
# where the words are the fluid's
FLOW_ROOTS: tuple[Path, ...] = (ROOT / 'modules' / 'flow', ROOT / 'modules' / 'render' / 'modules' / 'flow',
                                ROOT / 'apps' / 'hd_trio' / 'flow', ROOT / 'apps' / 'hd_trio' / 'render' / 'layers' / 'flow',
                                ROOT / 'apps' / 'deep_flow' / 'render' / 'layers' / 'view',
                                ROOT / 'apps' / 'low_flow' / 'render' / 'layers' / 'view')
FLOW_BANNED: list[tuple[str, str]] = [
    ('the quantity or boundary, not body alone (the flow)', r'^body$|^bodies$'),
]

# an app's own terms (smile's in .claude/rules/smile.md): banned in that app's code and settings files
APP_BANNED: dict[str, list[tuple[str, str]]] = {
    'smile': [
        ('wall, not player (WallCompositor, WALLS)', r'PlayerRender|PLAYERS|PlayersSettings|credit_(qr_)?players'),
        ('generator, not diffuse / GenMessage / pipeline', r'diffuse|GenMessage|GenState|PipelineSettings|^pipeline$'),
        ('bloom / fade, not destroy / destruct', r'[Dd]estruct|destroy_'),
        ('music_id, not audio_id', r'audio_id'),
        ('style_id, not movement_id', r'movement_id'),
        ('LaughterTest, not ScreenTest', r'ScreenTest|screen_test'),
        ('Sequence, not Seqence', r'Seqence'),
    ],
}


def app_of(path: Path) -> str | None:
    """The app a file belongs to, None for modules/."""
    parts: tuple[str, ...] = path.relative_to(ROOT).parts
    return parts[1] if len(parts) > 1 and parts[0] == 'apps' else None


def in_flow(path: Path) -> bool:
    """Whether a file is the flow's code."""
    return any(path.is_relative_to(root) for root in FLOW_ROOTS)


def patterns_for(path: Path) -> list[tuple[str, re.Pattern[str]]]:
    scoped: list[tuple[str, str]] = APP_BANNED.get(app_of(path) or '', []) + (FLOW_BANNED if in_flow(path) else [])
    return [(concept, re.compile(regex)) for concept, regex in BANNED + scoped]


def source_files() -> list[Path]:
    """Every .py under the roots, without the skipped folders (pruned, not walked: ComfyUI is large)."""
    files: list[Path] = []
    for root in ROOTS:
        for folder, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS and Path(folder, d) not in SKIPPED_PATHS)
            files.extend(Path(folder, name) for name in sorted(names) if name.endswith('.py'))
    return files


def names(path: Path) -> list[tuple[int, str]]:
    """Every NAME token of a file with its line."""
    with tokenize.open(path) as f:
        return [(tok.start[0], tok.string) for tok in tokenize.generate_tokens(f.readline) if tok.type == tokenize.NAME]


def settings_file_files() -> list[Path]:
    """Every settings file and every preset of the apps."""
    paths = [path for folder in SETTINGS_FILE_DIRS for path in [*sorted(folder.glob('*.json')),
                                                                  *sorted((folder.parent / 'presets').glob('*/*.json'))]]
    return [path for path in paths if not path.name.startswith('.')]


def stored_names(node: object, path: str = '') -> Iterator[tuple[str, str]]:
    """Every key of a JSON tree and every identifier-like string value, at every depth, with
    the dotted path of the key it sits at."""
    if isinstance(node, dict):
        for key, value in node.items():
            key_path = f"{path}.{key}" if path else key
            yield key_path, key
            yield from stored_names(value, key_path)
    elif isinstance(node, list):
        for value in node:
            yield from stored_names(value, path)
    elif isinstance(node, str) and node.isidentifier():
        yield path, node


class TestGlossary(unittest.TestCase):

    def test_no_identifier_uses_a_replaced_synonym(self) -> None:
        found: list[str] = []
        for path in source_files():
            patterns = patterns_for(path)
            for lineno, name in names(path):
                for concept, pattern in patterns:
                    if pattern.search(name):
                        found.append(f"{path.relative_to(ROOT).as_posix()}:{lineno} {name}  ({concept})")
        self.assertEqual(found, [], "identifiers that use a replaced synonym:\n" + '\n'.join(found))

    def test_no_settings_file_name_uses_a_replaced_synonym(self) -> None:
        found: list[str] = []
        for path in settings_file_files():
            patterns = patterns_for(path)
            settings_file = path.relative_to(ROOT).as_posix()
            for key_path, name in stored_names(json.loads(path.read_text(encoding='utf-8'))):
                if (settings_file, key_path) in STALE_SETTINGS_FILE_KEYS:
                    continue
                for concept, pattern in patterns:
                    if pattern.search(name):
                        found.append(f"{settings_file} {key_path}: {name}  ({concept})")
        self.assertEqual(found, [], "settings file keys or stored names that use a replaced synonym:\n" + '\n'.join(found))

    def test_every_settings_file_folder_has_settings_files(self) -> None:
        for folder in SETTINGS_FILE_DIRS:
            self.assertTrue(any(path for path in folder.glob('*.json') if not path.name.startswith('.')),
                            f"no settings files in {folder.relative_to(ROOT).as_posix()}")


if __name__ == '__main__':
    unittest.main()
