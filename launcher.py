import json
import logging
import os
os.environ.setdefault('DEPTHAI_LEVEL', 'error')  # suppress noisy unbooted-device warnings
import OpenGL
OpenGL.ERROR_CHECKING = False  # must be set before any other OpenGL import; per-call glGetError otherwise dominates the main thread
import sys
import threading
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from signal import signal, SIGINT

import psutil

from modules.utils import Waker, setup_logging, install_excepthooks, crash_summary, timing
from apps import APP_NAMES, App, load_app


def read_arguments() -> tuple[Namespace, list[str]]:
    """The launcher's arguments, its app filled in, and the rest: the app's own (`-app smile -h` lists them)."""
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument('-app',     '--app',            type=str,   default=None, choices=APP_NAMES, help='app to launch (default: from .app_select.json or first app)')
    parser.add_argument('-sim',     '--simulation',     action='store_true',        help='use prerecorded video with camera')
    parser.add_argument('-ni',      '--no-interface',   action='store_true',        help='do not open the settings panel in an Edge window')
    parser.add_argument('-v',       '--verbose',        action='store_true',        help='enable verbose (DEBUG) console output')
    parser.add_argument('-timing',  '--timing',         type=float, default=0.0,    help='seconds of timing session: write a timing report to logs/, then quit (0 = off)')
    parser.add_argument('-warmup',  '--timing-warmup',  type=float, default=30.0,   help='seconds before the timing session starts')
    parser.add_argument('-stamps',  '--timing-stamps',  type=str,   default='',     help="a timer whose every sample's stamp and time, from the app's start, the timing report holds")
    args, app_args = parser.parse_known_args()
    if args.app is None:
        args.app = read_app_select()    # its warnings go to stderr: the log file is named after the app
    return args, app_args


def read_app_select() -> str:
    """The app named in `.app_select.json`, else the first app."""
    path = Path(__file__).parent / ".app_select.json"
    try:
        data = json.loads(path.read_text())
        name = data.get("app", "")
        if name in APP_NAMES:
            return name
        logging.warning(".app_select.json: unknown app %r, falling back to first app", name)
    except FileNotFoundError:
        pass
    except json.JSONDecodeError as e:
        logging.warning(".app_select.json: invalid JSON (%s), falling back to first app", e)
    return APP_NAMES[0]


def tune_process() -> None:
    """The process's priority and the GIL's switch interval, as every app runs at."""
    psutil.Process(os.getpid()).nice(psutil.HIGH_PRIORITY_CLASS)    # over normal apps, below system processes
    # The time a thread waits for its turn at the interpreter. 0.5 ms starved the pose runner's callback queue
    # ("Callback queue full", pose recognition collapsed). Watch the pinned bar's Input, Output and Drops and
    # "Callback queue full" in the log; on a regression, remove this line (5 ms default).
    sys.setswitchinterval(0.002)


def tune_torch() -> None:
    """Torch's TF32 matmul and one CPU thread, when torch is installed."""
    try:
        import torch
    except ImportError:
        return
    torch.backends.cuda.matmul.allow_tf32 = True    # TF32 tensor cores on Ampere and later
    torch.set_num_threads(1)    # a host copy wakes torch's CPU pool, and its threads then spin until the next


def start_heartbeat(ended: threading.Event) -> None:
    """A debug line each minute with the time running, until `ended` is set."""
    start_time = time.perf_counter()

    def beat() -> None:
        while not ended.wait(60):
            elapsed = int(time.perf_counter() - start_time)
            logging.debug("Heartbeat — running for %d min %d s", elapsed // 60, elapsed % 60)

    threading.Thread(target=beat, daemon=True, name="heartbeat").start()


def start_timing_session(app: App, args: Namespace, log_dir: Path, ended: Waker,
                         stamps: timing.TimerStamps | None) -> None:
    """The timing session: after its warm-up, its report in `log_dir`, then the window loop ends; none when `ended`
    is set first."""
    if not args.simulation:
        logging.warning("Timing session without -sim: the report is not comparable to another run")

    def session() -> None:
        result = timing.run_session(args.timing_warmup, args.timing, ended)
        if result is None:
            return
        stats, drops = result
        timing.write_report(log_dir, args.app, args.simulation, args.timing_warmup, args.timing, stats, drops, stamps)
        app.render.stop()

    threading.Thread(target=session, daemon=True, name="timing").start()


def stop_app(app: App) -> None:
    """The app's teardown, once, on the main thread."""
    try:
        app.stop()
    except Exception:
        logging.exception("The app did not stop cleanly")


def log_threads_alive() -> None:
    """A warning for each thread that keeps the process from ending, by its name."""
    for thread in threading.enumerate():
        if thread is not threading.main_thread() and not thread.daemon:
            logging.warning("Thread %r is alive after the app's stop", thread.name)


def run_app(app: App, args: Namespace, log_dir: Path) -> None:
    """Start the app, run its window loop on the main thread (GLFW's rule) until it ends, and stop the app."""
    stamps: timing.TimerStamps | None = None
    if args.timing > 0 and args.timing_stamps:
        stamps = timing.TimerStamps(args.timing_stamps)
        stamps.start()
    elif args.timing_stamps:
        logging.warning("-stamps without -timing: no report holds them")
    try:
        app.start()
    except Exception:
        # a model that cannot load, among others: the app stops as at its end, its cameras closed
        logging.exception("The app cannot start")
        stop_app(app)
        # the guard of a half-started app's stop() lets it end only part: a thread it started may live on
        os._exit(1)

    heartbeat_ended = threading.Event()
    start_heartbeat(heartbeat_ended)
    timing_ended = Waker()
    if args.timing > 0:
        start_timing_session(app, args, log_dir, timing_ended, stamps)

    def on_interrupt(_sig, _frame) -> None:
        # on the main thread, inside the window loop: the loop ends, then the app stops
        logging.info("Received interrupt signal, shutting down...")
        app.render.stop()

    signal(SIGINT, on_interrupt)

    try:
        app.render.run()
    finally:
        timing_ended.set()      # windows closed before the session's end: no report
        heartbeat_ended.set()
        if stamps is not None:
            stamps.stop()
        stop_app(app)
    log_threads_alive()


def main() -> None:
    args, app_args = read_arguments()
    tune_process()
    tune_torch()
    log_file = setup_logging(verbose=args.verbose, name=args.app)
    install_excepthooks()
    logging.info("Starting  >>> %s <<<  pid: %s  simulation: %s", args.app, os.getpid(), args.simulation)
    logging.info("Logging to: %s", log_file)
    logging.info(crash_summary())

    app = load_app(args.app)(simulation=args.simulation, interface=not args.no_interface, args=app_args)
    run_app(app, args, log_file.parent)


if __name__ == '__main__':
    main()
