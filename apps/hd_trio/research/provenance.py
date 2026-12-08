"""Which code made a file: the repository's commit, or a build's, from `BUILD_COMMIT` beside this module."""

import subprocess
from pathlib import Path

BUILD_COMMIT: Path = Path(__file__).with_name('build_commit.txt')     # written by build_hd_player.bat, not in git
REPOSITORY: Path = Path(__file__).resolve().parents[3]


def commit() -> str | None:
    """The commit this code is of, with `-dirty` where the checkout holds changes; None where it cannot be told."""
    if BUILD_COMMIT.is_file():
        return BUILD_COMMIT.read_text(encoding='utf-8').strip() or None
    try:
        out = subprocess.run(['git', '-C', str(REPOSITORY), 'describe', '--always', '--dirty', '--abbrev=12'],
                             capture_output=True, text=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None
