"""When an app's pictures are shown: Intel PresentMon's trace of every present, beside the window loop's own stamps
of its swaps (`Render swap`), as one row of WINDOW.md's table.

PresentMon lists an OpenGL app's presents with Runtime "Other" and does not see its swap call, so the call is read
from the loop: the timing report's stamp of each swap's return (`launcher.py -stamps`), less its wait. A picture is
PresentMon's row and the loop's swap of the same count from the window's first. Both stamp with Windows' performance
counter; `time.perf_counter` is that counter in seconds, checked at the start.

The capture counts when one of the app's swap chains lists as many presents, up to the loop's last stamp, as the loop
swapped, and nearly every one of them starts inside its own swap's call. The table's numbers are read after the
report's warm-up, from the loop's first swap.

PresentMon's columns (its default metrics with --qpc_time, read in its source at v2.6.1, `CsvOutput.cpp`):
`TimeInQPC` the present's start, `MsUntilDisplayed` from there to shown (NA: never shown), `MsBetweenDisplayChange`
from the last shown picture (NA when not shown), `PresentMode`, `SwapChainAddress`, `ProcessID`.

PresentMon's trace needs an administrator or a user in Windows' `Performance Log Users` group.

    .venv/Scripts/python scripts/present_capture.py --presentmon PRESENTMON.exe -app low_flow
    .venv/Scripts/python scripts/present_capture.py --presentmon PRESENTMON.exe -app deep_flow -- -extra -app -args
    .venv/Scripts/python scripts/present_capture.py --csv CAPTURE.csv --report TIMING.json     # read a capture again
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import psutil

ROOT: Path = Path(__file__).resolve().parent.parent
SESSION: str = 'PoserPresentCapture'     # PresentMon's trace session, by name: one at a time
TIMER: str = 'Render swap'
MATCH_SHARE: float = 0.95                # the share of presents that start inside their swap's call, for a match
MATCH_SLACK_S: float = 0.0005            # around the call: the stamps are read just outside it
CLOCK_TOLERANCE_S: float = 0.001
MISSED_FACTOR: float = 1.5               # a display change over this many refreshes is a missed refresh


def qpc() -> tuple[int, int]:
    """Windows' performance counter and its frequency (ticks per s)."""
    kernel32 = ctypes.windll.kernel32
    count, frequency = ctypes.c_int64(), ctypes.c_int64()
    kernel32.QueryPerformanceFrequency(ctypes.byref(frequency))
    kernel32.QueryPerformanceCounter(ctypes.byref(count))
    return count.value, frequency.value


def check_clocks() -> float:
    """The difference (s) between `time.perf_counter()` and the performance counter in seconds, read together."""
    before: float = time.perf_counter()
    count, frequency = qpc()
    after: float = time.perf_counter()
    return count / frequency - (before + after) / 2.0


@dataclass(frozen=True)
class Present:
    """One row of PresentMon's file."""
    pid: int
    swap_chain: str
    mode: str
    start_s: float                          # the present's start, performance counter in s
    until_displayed_ms: float | None        # None: never shown
    between_display_change_ms: float | None


def _number(text: str) -> float | None:
    return None if text in ('', 'NA') else float(text)


def read_presents(path: Path) -> list[Present]:
    """PresentMon's rows, in the order of their start."""
    _, frequency = qpc()
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        wanted = ('ProcessID', 'SwapChainAddress', 'PresentMode', 'TimeInQPC', 'MsUntilDisplayed', 'MsBetweenDisplayChange')
        missing = [name for name in wanted if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'{path}: no column {missing}; the columns are {reader.fieldnames}')
        presents = [Present(int(row['ProcessID']), row['SwapChainAddress'], row['PresentMode'],
                            int(row['TimeInQPC']) / frequency, _number(row['MsUntilDisplayed']),
                            _number(row['MsBetweenDisplayChange'])) for row in reader]
    return sorted(presents, key=lambda p: p.start_s)


def match(presents: list[Present], calls: list[float], returns: list[float],
          pids: set[int] | None = None) -> tuple[list[Present] | None, list[str]]:
    """The presents of the swap chain whose rows are the loop's swaps, count for count, and a line per swap chain
    on how it matched; None when none does."""
    groups: dict[tuple[int, str], list[Present]] = {}
    for present in presents:
        if pids is None or present.pid in pids:
            groups.setdefault((present.pid, present.swap_chain), []).append(present)
    last: float = returns[-1] + MATCH_SLACK_S if returns else 0.0
    lines: list[str] = []
    best: tuple[float, list[Present]] | None = None
    for (pid, swap_chain), rows in groups.items():
        rows = [p for p in rows if p.start_s <= last]
        inside: int = sum(1 for p, call, ret in zip(rows, calls, returns)
                          if call - MATCH_SLACK_S <= p.start_s <= ret + MATCH_SLACK_S)
        share: float = inside / len(calls) if calls else 0.0
        lines.append(f'pid {pid} swap chain {swap_chain}: {len(rows)} presents for {len(calls)} swaps, '
                     f'{share:.1%} start inside their swap')
        if len(rows) == len(calls) and share >= MATCH_SHARE and (best is None or share > best[0]):
            best = (share, rows)
    return (best[1] if best else None), lines


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float('nan')
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(p / 100.0 * (len(ordered) - 1))))]


@dataclass(frozen=True)
class Summary:
    """The table's numbers for one window over its pictures."""
    pictures: int
    dropped: int                        # never shown
    mode: str                           # the most common PresentMode
    mode_share: float
    swap_wait_ms: float                 # the median
    call_to_shown_ms: float             # the median, from the swap's call to shown
    call_to_shown_p95_ms: float
    missed_share: float                 # shown pictures whose display change is over a refresh


def summarize(pictures: list[Present], calls: list[float], returns: list[float], refresh_hz: float) -> Summary:
    """The numbers of matched pictures, each with its swap's call and return."""
    shown: list[float] = [(p.start_s + p.until_displayed_ms / 1000.0 - call) * 1000.0
                          for p, call in zip(pictures, calls) if p.until_displayed_ms is not None]
    changes: list[float] = [p.between_display_change_ms for p in pictures if p.between_display_change_ms is not None]
    missed: int = sum(1 for ms in changes if ms > MISSED_FACTOR * 1000.0 / refresh_hz)
    modes = Counter(p.mode for p in pictures)
    mode, mode_count = modes.most_common(1)[0] if modes else ('', 0)
    waits: list[float] = [(ret - call) * 1000.0 for call, ret in zip(calls, returns)]
    return Summary(len(pictures), len(pictures) - len(shown), mode, mode_count / max(1, len(pictures)),
                   statistics.median(waits) if waits else float('nan'),
                   statistics.median(shown) if shown else float('nan'), percentile(shown, 95.0),
                   missed / max(1, len(changes)))


def swaps(report: dict) -> tuple[list[float], list[float]]:
    """The loop's swaps from the timing report's stamps: each one's call and return (perf_counter s)."""
    stamps = report.get('stamps')
    if not stamps or stamps.get('timer') != TIMER:
        raise ValueError(f'the timing report holds no stamps of "{TIMER}": run the launcher with -stamps "{TIMER}"')
    returns: list[float] = list(stamps['timestamp_s'])
    calls: list[float] = [ret - ms / 1000.0 for ret, ms in zip(returns, stamps['time_ms'])]
    return calls, returns


def after(start: float, pictures: list[Present], calls: list[float], returns: list[float]
          ) -> tuple[list[Present], list[float], list[float]]:
    """The pictures whose swap was called from `start` on."""
    kept = [(p, c, r) for p, c, r in zip(pictures, calls, returns) if c >= start]
    return [k[0] for k in kept], [k[1] for k in kept], [k[2] for k in kept]


def table_row(name: str, summary: Summary) -> str:
    return (f'| {name:<10} | {summary.mode:<34} | {summary.pictures:>8} | {summary.dropped:>7} | '
            f'{summary.swap_wait_ms:>9.2f} | {summary.call_to_shown_ms:>13.2f} | {summary.call_to_shown_p95_ms:>8.2f} | '
            f'{summary.missed_share:>15.1%} |')


TABLE_HEAD: str = ('| Run        | Present mode                       | Pictures | Dropped | Swap wait | Call to shown | p95      | Missed refreshes |\n'
                   '|------------|------------------------------------|----------|---------|-----------|---------------|----------|------------------|')


class PresentMon:
    """PresentMon's console application tracing every python.exe present into a file, until `stop()`."""

    def __init__(self, exe: Path, csv_path: Path) -> None:
        self.exe = exe
        self.csv_path = csv_path
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        """The trace started; raises when PresentMon ends at once (no right to trace, among others)."""
        self._process = subprocess.Popen(
            [str(self.exe), '--process_name', 'python.exe', '--output_file', str(self.csv_path), '--qpc_time',
             '--no_console_stats', '--session_name', SESSION, '--stop_existing_session'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            output, _ = self._process.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            return
        raise RuntimeError(f'PresentMon ended at once: {output.decode(errors="replace").strip()}')

    def stop(self) -> None:
        """The trace ended and its file written."""
        if self._process is None:
            return
        subprocess.run([str(self.exe), '--terminate_existing_session', '--session_name', SESSION],
                       capture_output=True, timeout=10.0)
        try:
            self._process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._process = None


def run_app(app: str, seconds: float, warmup: float, extra: list[str]) -> tuple[set[int], float]:
    """The app's timing run with the swap's stamps; its process and every one it started, and when it started."""
    started: float = time.time()
    command = [sys.executable, str(ROOT / 'launcher.py'), '-app', app, '-sim', '-ni', '-timing', str(seconds),
               '-warmup', str(warmup), '-stamps', TIMER, *extra]
    process = psutil.Popen(command, cwd=str(ROOT))
    pids: set[int] = {process.pid}
    deadline: float = time.perf_counter() + warmup + seconds + 120.0
    try:
        while process.poll() is None:
            try:
                pids.update(child.pid for child in process.children(recursive=True))
            except psutil.Error:
                pass
            if time.perf_counter() > deadline:
                print('the app ran past its time: stopped')
                break
            time.sleep(0.5)
    finally:
        if process.poll() is None:
            for child in process.children(recursive=True):
                child.kill()
            process.kill()
    return pids, started


def newest_report(app: str, since: float) -> Path:
    reports = [p for p in (ROOT / 'logs').glob(f'timing_{app}_*.json') if p.stat().st_mtime >= since]
    if not reports:
        raise FileNotFoundError(f'no timing report of {app} written since the run started')
    return max(reports, key=lambda p: p.stat().st_mtime)


def analyse(csv_path: Path, report_path: Path, refresh_hz: float, name: str, pids: set[int] | None = None) -> int:
    report = json.loads(report_path.read_text(encoding='utf-8'))
    calls, returns = swaps(report)
    presents = read_presents(csv_path)
    pictures, lines = match(presents, calls, returns, pids)
    for line in lines:
        print('  ' + line)
    if pictures is None:
        print('the capture does not count: no swap chain lists the loop\'s swaps')
        return 1
    if calls:
        pictures, calls, returns = after(calls[0] + float(report.get('warmup_s', 0.0)), pictures, calls, returns)
    summary = summarize(pictures, calls, returns, refresh_hz)
    print(f'commit {report.get("commit", "")}, PresentMode {summary.mode} on {summary.mode_share:.0%} of the pictures')
    print(TABLE_HEAD)
    print(table_row(name, summary))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--presentmon', type=Path, help="PresentMon's console application")
    parser.add_argument('-app', '--app', type=str, default='low_flow')
    parser.add_argument('--seconds', type=float, default=60.0, help='the timing session (s)')
    parser.add_argument('--warmup', type=float, default=10.0, help='before the timing session (s)')
    parser.add_argument('--refresh', type=float, default=60.0, help="the v-sync window's display rate (Hz)")
    parser.add_argument('--out', type=Path, default=None, help="where PresentMon's file goes (default: beside PresentMon)")
    parser.add_argument('--csv', type=Path, help='read this capture again, with --report')
    parser.add_argument('--report', type=Path, help='its timing report')
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != '--']

    difference: float = check_clocks()
    print(f'perf_counter less the performance counter: {difference * 1e6:.1f} us')
    if abs(difference) > CLOCK_TOLERANCE_S:
        print('the capture does not count: perf_counter is not the performance counter')
        return 1

    if args.csv is not None:
        if args.report is None:
            parser.error('--csv needs --report')
        return analyse(args.csv, args.report, args.refresh, args.app)
    if args.presentmon is None:
        parser.error('--presentmon or --csv')

    for process in psutil.process_iter(['name', 'cmdline']):
        cmdline = process.info.get('cmdline') or []
        if any(part.endswith('launcher.py') for part in cmdline):
            print(f'an app is running (pid {process.pid}): stop it first')
            return 1

    out: Path = args.out or args.presentmon.parent
    out.mkdir(parents=True, exist_ok=True)
    csv_path: Path = out /f'present_{args.app}_{time.strftime("%Y%m%d_%H%M%S")}.csv'
    presentmon = PresentMon(args.presentmon, csv_path)
    presentmon.start()
    try:
        pids, started = run_app(args.app, args.seconds, args.warmup, extra)
    finally:
        presentmon.stop()
    report_path: Path = newest_report(args.app, started)
    print(f'PresentMon: {csv_path}\ntiming report: {report_path}')
    return analyse(csv_path, report_path, args.refresh, args.app, pids)


if __name__ == '__main__':
    sys.exit(main())
