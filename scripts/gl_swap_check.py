"""What the driver does around a v-synced swap, in the window loop's shape: a borderless v-synced window the size of
the 3840 x 2160 monitor and a second window swapped at interval 0, each drawn as a clear, the v-synced window swapped
last, a fence after its swap.

Four loops of 10 s each, under Intel PresentMon as `present_capture.py` runs it:

1. today: the hold before the draw waits for the swap before last, one frame in flight;
2. the same with `wglDelayBeforeSwapNV` (WGL_NV_delay_before_swap) called 8 ms before each swap, at the tick's start;
3. no frame in flight (the tick starts once the last swap's fence has passed), with the call;
4. that with every 60th tick made late on purpose: 12 ms of work after the call.

Per loop, as medians: the call's returns (TRUE of all), its wait, the swap's wait, the time from a fence made to
passed (a GPU time stamp at the fence, on the CPU's clock by one reading at the start), the time from the call's
return to the picture shown, from the swap's call to shown, and the share of missed refreshes. It stamps its own
swaps and reads PresentMon's file as `present_capture.py` does. 40 s; it opens two windows; run it only while no app is
running.

    .venv/Scripts/python scripts/gl_swap_check.py --presentmon PRESENTMON.exe
"""

from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import glfw
import numpy as np
from OpenGL.GL import GL_COLOR_BUFFER_BIT, GL_QUERY_RESULT, GL_QUERY_RESULT_AVAILABLE, GL_SYNC_FLUSH_COMMANDS_BIT, \
    GL_SYNC_GPU_COMMANDS_COMPLETE, GL_TIMESTAMP, glClear, glClearColor, glClientWaitSync, glDeleteSync, glFenceSync, \
    glFinish, glFlush, glGenQueries, glGetInteger64v, glGetQueryObjecti64v, glGetQueryObjectiv, glQueryCounter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import present_capture as pc  # noqa: E402

LOOP_S: float = 10.0
SETTLE_S: float = 1.0                    # before the first loop, left out of the table
DELAY_S: float = 0.008                   # the call's time before the swap
LATE_S: float = 0.012                    # a late tick's work
LATE_EVERY: int = 60
FENCE_TIMEOUT_NS: int = 100_000_000
MONITOR_SIZE: tuple[int, int] = (3840, 2160)


@dataclass(frozen=True)
class Loop:
    name: str
    frames_in_flight: int                # 1: today's hold; 0: no tick while the last picture is in line
    delay: bool                          # the call before each tick
    late_every: int = 0                  # every n-th tick late; 0 never


LOOPS: tuple[Loop, ...] = (
    Loop('today', 1, False),
    Loop('call', 1, True),
    Loop('none in flight', 0, True),
    Loop('late', 0, True, LATE_EVERY),
)


@dataclass
class Tick:
    """One tick's stamps (perf_counter s)."""
    loop: int                                    # an index in LOOPS; -1 while settling
    call_ok: bool | None = None                  # the delay call's return; None: not called
    call_start: float = 0.0
    call_return: float = 0.0
    swap_call: float = 0.0
    swap_return: float = 0.0
    fence_made: float = 0.0
    fence_passed: float | None = None            # from the GPU's time stamp


def scalar(value: object) -> int:
    """A GL query's one value, as PyOpenGL hands it back: a number or an array of one."""
    return int(np.asarray(value).reshape(-1)[0])


@dataclass
class Gpu:
    """The GPU's time stamps after each paced swap, read once they are there."""
    offset_s: float = 0.0                        # the CPU's clock less the GPU's
    pending: list[tuple[int, Tick]] = field(default_factory=list)
    free: list[int] = field(default_factory=list)

    def calibrate(self) -> None:
        glFinish()
        before: float = time.perf_counter()
        gpu_ns: int = scalar(glGetInteger64v(GL_TIMESTAMP))
        after: float = time.perf_counter()
        self.offset_s = (before + after) / 2.0 - gpu_ns / 1e9

    def stamp(self, tick: Tick) -> None:
        query: int = self.free.pop() if self.free else scalar(glGenQueries(1))
        glQueryCounter(query, GL_TIMESTAMP)
        self.pending.append((query, tick))

    def read(self, wait: bool = False) -> None:
        while self.pending:
            query, tick = self.pending[0]
            if not wait and not scalar(glGetQueryObjectiv(query, GL_QUERY_RESULT_AVAILABLE)):
                return
            tick.fence_passed = scalar(glGetQueryObjecti64v(query, GL_QUERY_RESULT)) / 1e9 + self.offset_s
            self.free.append(query)
            self.pending.pop(0)


def monitor_of_size(size: tuple[int, int]) -> glfw._GLFWmonitorPointerT:
    for monitor in glfw.get_monitors():
        mode = glfw.get_video_mode(monitor)
        if (mode.size.width, mode.size.height) == size:
            return monitor
    print(f'no {size[0]} x {size[1]} monitor: the primary')
    return glfw.get_primary_monitor()


def make_windows() -> tuple[glfw._GLFWwindowPointerT, glfw._GLFWwindowPointerT, float]:
    """The borderless v-synced window on its monitor, the second window, and the monitor's refresh rate."""
    if not glfw.init():
        raise RuntimeError('GLFW did not start')
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 6)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    monitor = monitor_of_size(MONITOR_SIZE)
    mode = glfw.get_video_mode(monitor)
    x, y = glfw.get_monitor_pos(monitor)
    second = glfw.create_window(640, 360, 'gl swap check: second', None, None)
    paced = glfw.create_window(mode.size.width, mode.size.height, 'gl swap check', None, None)
    if not paced or not second:
        raise RuntimeError('no GL window')
    glfw.set_window_attrib(paced, glfw.DECORATED, glfw.FALSE)
    glfw.set_window_monitor(paced, None, x, y, mode.size.width, mode.size.height, 0)  # pyright: ignore[reportArgumentType]
    glfw.make_context_current(second)
    glfw.swap_interval(0)
    glfw.make_context_current(paced)
    glfw.swap_interval(1)
    glfw.focus_window(paced)
    return paced, second, float(mode.refresh_rate)


def delay_call(window: glfw._GLFWwindowPointerT):
    """The call on the paced window's device context, or None when it cannot be imported or the driver lacks it."""
    try:
        from OpenGL.raw.WGL.NV.delay_before_swap import wglDelayBeforeSwapNV
    except Exception as e:      # the import fails off Windows
        print(f'wglDelayBeforeSwapNV cannot be imported: {e}')
        return None
    if not wglDelayBeforeSwapNV:
        print('the driver has no wglDelayBeforeSwapNV')
        return None
    hdc = ctypes.windll.user32.GetDC(glfw.get_win32_window(window))
    return lambda seconds: bool(wglDelayBeforeSwapNV(hdc, seconds))


def spin(seconds: float) -> None:
    end: float = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def run(paced: glfw._GLFWwindowPointerT, second: glfw._GLFWwindowPointerT) -> list[Tick]:
    glfw.make_context_current(paced)
    call = delay_call(paced)
    gpu = Gpu()
    gpu.calibrate()
    fences: list[object] = []
    ticks: list[Tick] = []
    schedule: list[tuple[int, float]] = [(-1, SETTLE_S)] + [(i, LOOP_S) for i in range(len(LOOPS))]
    count: int = 0
    for index, seconds in schedule:
        loop: Loop = LOOPS[index] if index >= 0 else LOOPS[0]
        end: float = time.perf_counter() + seconds
        while time.perf_counter() < end and not glfw.window_should_close(paced):
            tick = Tick(index)
            count += 1
            glfw.make_context_current(paced)
            gpu.read()
            while len(fences) > loop.frames_in_flight:      # 1: the swap before last; 0: the last
                fence = fences.pop(0)
                glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, FENCE_TIMEOUT_NS)
                glDeleteSync(fence)
            if loop.delay and call is not None:
                tick.call_start = time.perf_counter()
                tick.call_ok = call(DELAY_S)
                tick.call_return = time.perf_counter()
            if loop.late_every and count % loop.late_every == 0:
                spin(LATE_S)
            shade: float = (count % 60) / 60.0
            glfw.make_context_current(second)
            glClearColor(shade, 0.0, 0.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)
            glfw.swap_buffers(second)
            glfw.make_context_current(paced)
            glClearColor(0.0, shade, 0.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)
            tick.swap_call = time.perf_counter()
            glfw.swap_buffers(paced)
            tick.swap_return = time.perf_counter()
            fences.append(glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0))
            tick.fence_made = time.perf_counter()
            gpu.stamp(tick)
            glFlush()
            ticks.append(tick)
            glfw.poll_events()
    glfw.make_context_current(paced)
    gpu.read(wait=True)
    for fence in fences:
        glDeleteSync(fence)
    return ticks


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float('nan')


TABLE_HEAD: str = ('| Loop           | Call TRUE | Call wait | Swap wait | Fence passed | Return to shown | Call to shown | Missed refreshes |\n'
                   '|----------------|-----------|-----------|-----------|--------------|-----------------|---------------|------------------|')


def table(ticks: list[Tick], pictures: list[pc.Present] | None, refresh_hz: float) -> list[dict[str, float]]:
    """The table's rows, printed, and their numbers (ms; shares from 0 to 1)."""
    print(TABLE_HEAD)
    rows: list[dict[str, float]] = []
    notes: list[str] = []
    for index, loop in enumerate(LOOPS):
        mine = [(k, t) for k, t in enumerate(ticks) if t.loop == index]
        called = [t for _, t in mine if t.call_ok is not None]
        row: dict[str, float] = {
            'call_true': sum(1 for t in called if t.call_ok) / len(called) if called else float('nan'),
            'call_wait': median([(t.call_return - t.call_start) * 1000.0 for t in called]),
            'swap_wait': median([(t.swap_return - t.swap_call) * 1000.0 for _, t in mine]),
            'fence': median([(t.fence_passed - t.fence_made) * 1000.0 for _, t in mine if t.fence_passed is not None]),
            'return_to_shown': float('nan'), 'call_to_shown': float('nan'), 'missed': float('nan'),
        }
        if pictures is not None:
            shown: list[tuple[int, Tick, float]] = []
            for k, t in mine:
                until: float | None = pictures[k].until_displayed_ms
                if until is not None:
                    shown.append((k, t, pictures[k].start_s + until / 1000.0))
            row['return_to_shown'] = median([(s - t.call_return) * 1000.0 for _, t, s in shown if t.call_ok is not None])
            row['call_to_shown'] = median([(s - t.swap_call) * 1000.0 for _, t, s in shown])
            summary = pc.summarize([pictures[k] for k, _ in mine], [t.swap_call for _, t in mine],
                                   [t.swap_return for _, t in mine], refresh_hz)
            row['missed'] = summary.missed_share
            notes.append(f'{loop.name}: PresentMode {summary.mode} on {summary.mode_share:.0%}, {summary.dropped} never shown')
        rows.append(row)
        call_true: str = 'n/a' if not called else f'{row["call_true"]:.0%}'
        print(f'| {loop.name:<14} | {call_true:>9} | {row["call_wait"]:>9.2f} | {row["swap_wait"]:>9.2f} | '
              f'{row["fence"]:>12.2f} | {row["return_to_shown"]:>15.2f} | {row["call_to_shown"]:>13.2f} | '
              f'{row["missed"]:>16.1%} |')
    for note in notes:
        print(note)
    return rows


def answer(rows: list[dict[str, float]], refresh_hz: float) -> None:
    """The three questions, each read from one column (deductions from the medians)."""
    period_ms: float = 1000.0 / refresh_hz
    call, none_in_flight = rows[1], rows[2]
    sleeps: bool = call['call_true'] > 0.9 and call['call_wait'] > 1.0
    print(f'the call is there and sleeps in a borderless window (Call TRUE, Call wait, loop "call"): {"yes" if sleeps else "no"}')
    at_once: bool = none_in_flight['swap_wait'] < 1.0
    print(f'a swap with no picture in line returns at once (Swap wait, loop "none in flight"): {"yes" if at_once else "no"}')
    later = call['return_to_shown']
    if later != later:          # NaN: no PresentMon
        print('the call with a picture in line waits for the refresh after it (Return to shown, loop "call"): not read')
    else:
        print(f'the call with a picture in line waits for the refresh after it (Return to shown, loop "call"): '
              f'{"yes" if later < period_ms else "no"}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--presentmon', type=Path, help="PresentMon's console application; without it no shown times")
    args = parser.parse_args()

    difference: float = pc.check_clocks()
    print(f'perf_counter less the performance counter: {difference * 1e6:.1f} us')
    if abs(difference) > pc.CLOCK_TOLERANCE_S:
        print('perf_counter is not the performance counter: no capture')
        return 1
    presentmon: pc.PresentMon | None = None
    csv_path: Path | None = None
    if args.presentmon is not None:
        path: Path = args.presentmon.parent / f'present_gl_swap_check_{time.strftime("%Y%m%d_%H%M%S")}.csv'
        csv_path = path
        presentmon = pc.PresentMon(args.presentmon, path)
        presentmon.start()
    try:
        paced, second, refresh_hz = make_windows()
        try:
            ticks = run(paced, second)
        finally:
            glfw.terminate()
    finally:
        if presentmon is not None:
            presentmon.stop()
    print(f'{len(ticks)} ticks at {refresh_hz:.0f} Hz')

    pictures: list[pc.Present] | None = None
    if csv_path is not None:
        print(f'PresentMon: {csv_path}')
        calls = [t.swap_call for t in ticks]
        returns = [t.swap_return for t in ticks]
        pictures, lines = pc.match(pc.read_presents(csv_path), calls, returns, {os.getpid()})
        for line in lines:
            print('  ' + line)
        if pictures is None:
            print('the capture does not count: no swap chain lists the swaps')
            return 1
    answer(table(ticks, pictures, refresh_hz), refresh_hz)
    return 0


if __name__ == '__main__':
    sys.exit(main())
