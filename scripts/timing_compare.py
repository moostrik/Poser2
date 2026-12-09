"""Compare timing reports of `launcher.py -timing`: one or more runs of a baseline and of a new build.

    python scripts/timing_compare.py --baseline logs/timing_deep_flow_<base>.json [...] --new logs/timing_deep_flow_<new>.json [...]

A side's value is the median over its runs: of the runs' means, of their p95s and of their drops, so one run's luck
does not decide. A timer passes when its mean is at most `--tolerance` percent above the baseline's and its p95 at
most twice that: a p95 of a few milliseconds moves several percent between two runs on the same build. A stage passes
when it dropped no more than in the baseline. The exit code is 1 when a timer or a stage fails or a timer is missing
from the new reports.
"""

import json
import statistics
import sys
from argparse import ArgumentParser
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _change(base: float, new: float) -> float:
    return (new - base) / base * 100.0 if base > 0 else 0.0


def _timers(reports: list[dict]) -> dict[str, dict[str, float]]:
    """Per timer, the medians over the runs that have it of its count, mean and p95."""
    names: set[str] = {name for report in reports for name in report['timers']}
    medians: dict[str, dict[str, float]] = {}
    for name in names:
        runs: list[dict[str, float]] = [report['timers'][name] for report in reports if name in report['timers']]
        medians[name] = {key: statistics.median(run[key] for run in runs) for key in ('count', 'mean', 'p95')}
    return medians


def _drops(reports: list[dict]) -> dict[str, float]:
    """Per stage, the median of the runs' drops; a run without the stage counts 0."""
    stages: set[str] = {stage for report in reports for stage in report.get('drops', {})}
    return {stage: statistics.median(report.get('drops', {}).get(stage, 0) for report in reports) for stage in stages}


def _commits(reports: list[dict]) -> str:
    return ', '.join(dict.fromkeys(report['commit'] for report in reports))


def main() -> int:
    assert __doc__ is not None
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--baseline', type=Path, nargs='+', required=True, help='the baseline\'s reports')
    parser.add_argument('--new', type=Path, nargs='+', required=True, help='the new build\'s reports')
    parser.add_argument('--tolerance', type=float, default=5.0, help='percent a mean may be slower (default 5); p95 may be twice that')
    args = parser.parse_args()

    base_reports, new_reports = [_load(path) for path in args.baseline], [_load(path) for path in args.new]
    apps: set[str] = {report['app'] for report in base_reports + new_reports}
    if len(apps) > 1:
        print(f"Different apps: {', '.join(sorted(apps))}")
        return 1

    print(f"{apps.pop()}: {_commits(base_reports)} ({len(base_reports)} runs) -> {_commits(new_reports)} ({len(new_reports)} runs)")
    base_packages, new_packages = base_reports[0]['packages'], new_reports[0]['packages']
    for name in sorted(set(base_packages) | set(new_packages)):
        old_v, new_v = base_packages.get(name, '-'), new_packages.get(name, '-')
        if old_v != new_v:
            print(f"  {name:<22} {old_v} -> {new_v}")
    print()

    base_timers, new_timers = _timers(base_reports), _timers(new_reports)
    header = f"{'timer':<34} {'count':^13} {'mean ms':^17} {'change':>7} {'p95 ms':^17} {'change':>7}  result"
    print(header)
    print('-' * len(header))
    failed = False
    for name in sorted(set(base_timers) | set(new_timers)):
        b, n = base_timers.get(name), new_timers.get(name)
        if b is None or n is None:
            print(f"{name:<34} {'only in ' + ('new' if b is None else 'baseline'):>13}")
            failed = failed or n is None
            continue
        mean_change, p95_change = _change(b['mean'], n['mean']), _change(b['p95'], n['p95'])
        ok = mean_change <= args.tolerance and p95_change <= 2 * args.tolerance
        failed = failed or not ok
        print(f"{name:<34} {b['count']:>6.0f}/{n['count']:<6.0f} {b['mean']:>8.3f}/{n['mean']:<8.3f} {mean_change:>+6.1f}% "
              f"{b['p95']:>8.3f}/{n['p95']:<8.3f} {p95_change:>+6.1f}%  {'ok' if ok else 'SLOWER'}")

    print()
    base_drops, new_drops = _drops(base_reports), _drops(new_reports)
    header = f"{'drops':<40} {'baseline':>9} {'new':>9}  result"
    print(header)
    print('-' * len(header))
    for stage in sorted(set(base_drops) | set(new_drops)):
        b_drops, n_drops = base_drops.get(stage, 0), new_drops.get(stage, 0)
        ok = n_drops <= b_drops
        failed = failed or not ok
        print(f"{stage:<40} {b_drops:>9g} {n_drops:>9g}  {'ok' if ok else 'MORE'}")

    print()
    print('FAIL' if failed else 'PASS', f"(medians; tolerance: mean {args.tolerance:.0f}%, p95 {2 * args.tolerance:.0f}%, no more drops)")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
