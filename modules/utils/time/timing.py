"""Timing sessions: the samples of every PerformanceTimer and the drops of every stage over a fixed
stretch of a run, as JSON.

`launcher.py -timing <seconds>` runs one: it waits out the warm-up, keeps every sample for the
given seconds, writes the report next to the log and stops the app. `-stamps <timer>` adds the
stamp and time of every sample of that timer from the app's start. `scripts/timing_compare.py`
compares reports.
"""

import json
import logging
import platform
import subprocess
import threading
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

from ..drop_warning import DropWarning
from .performance_timer import PerformanceTimer
from .waker import Waker

logger = logging.getLogger(__name__)

# The packages whose versions a report names: the ones an upgrade can make faster or slower
TIMED_PACKAGES: tuple[str, ...] = (
    'numpy', 'opencv-python', 'torch', 'tensorrt',
    'onnxruntime-gpu', 'depthai', 'PyOpenGL', 'PyOpenGL-accelerate', 'glfw',
)


def package_versions() -> dict[str, str]:
    """Installed versions of `TIMED_PACKAGES`; `tensorrt` also matches `tensorrt-cu12` and `-cu13`."""
    versions: dict[str, str] = {}
    for dist in metadata.distributions():
        name: str = dist.metadata['Name'] or ''
        for wanted in TIMED_PACKAGES:
            if name.lower() == wanted.lower() or (wanted == 'tensorrt' and name.lower().startswith('tensorrt-cu')
                                                  and not name.lower().endswith(('-libs', '-bindings'))):
                versions[name] = dist.version
    return dict(sorted(versions.items()))


def git_commit() -> str:
    """The checked-out commit, with `-dirty` when the tree has changes; empty without git."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=root,
                                capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''
    return commit


class TimerStamps:
    """Every sample of one timer between `start()` and `stop()`: its stamp (perf_counter, s) and its time (ms)."""

    def __init__(self, name: str) -> None:
        self.name: str = name.strip()
        self._lock = threading.Lock()
        self._timestamps: list[float] = []
        self._times_ms: list[float] = []

    def start(self) -> None:
        PerformanceTimer.add_sample_callback(self._on_sample)

    def stop(self) -> None:
        PerformanceTimer.remove_sample_callback(self._on_sample)

    def report(self) -> dict[str, object]:
        """The samples so far, for the timing report."""
        with self._lock:
            return {'timer': self.name, 'timestamp_s': list(self._timestamps), 'time_ms': list(self._times_ms)}

    def _on_sample(self, name: str, time_ms: float, timestamp: float) -> None:
        if name != self.name:
            return
        with self._lock:
            self._timestamps.append(timestamp)
            self._times_ms.append(time_ms)


def run_session(warmup: float, duration: float, stop: Waker) -> tuple[dict[str, dict[str, float]], dict[str, int]] | None:
    """Wait `warmup` seconds, then keep every timer's samples for `duration` seconds.

    Returns the statistics per timer and the drops per stage in the session (`DropWarning.totals`, every stage known
    at its end), or None when `stop` is set before the session ends.
    """
    if stop.wait(time.perf_counter() + warmup):
        return None
    logger.info("Timing session started: %.0f s", duration)
    drops_before: dict[str, int] = DropWarning.totals()
    PerformanceTimer.start_session()
    stopped = stop.wait(time.perf_counter() + duration)
    stats = PerformanceTimer.stop_session()
    drops_after: dict[str, int] = DropWarning.totals()
    if stopped:
        logger.warning("Timing session stopped early, no report written")
        return None
    drops: dict[str, int] = {stage: total - drops_before.get(stage, 0) for stage, total in sorted(drops_after.items())}
    return stats, drops


def write_report(log_dir: Path, app: str, simulation: bool, warmup: float, duration: float,
                 stats: dict[str, dict[str, float]], drops: dict[str, int], stamps: TimerStamps | None = None) -> Path:
    """Write the session's report as `timing_<app>_<date>_<time>.json` in `log_dir`; with `stamps`, every sample of
    its timer so far."""
    path = log_dir / f"timing_{app}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report: dict[str, object] = {
        'app': app,
        'simulation': simulation,
        'warmup_s': warmup,
        'duration_s': duration,
        'commit': git_commit(),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': package_versions(),
        'timers': stats,
        'drops': drops,
    }
    if stamps is not None:
        report['stamps'] = stamps.report()
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    logger.info("Timing report written: %s", path)
    return path
