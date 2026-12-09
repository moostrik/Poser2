import json
import logging
import os
os.environ.setdefault('DEPTHAI_LEVEL', 'error')  # suppress noisy unbooted-device warnings
import OpenGL
OpenGL.ERROR_CHECKING = False  # must be set before any other OpenGL import; per-call glGetError otherwise dominates the main thread
import sys
import time
from argparse import ArgumentParser
from inspect import signature
from pathlib import Path
from signal import signal, SIGINT
from threading import Event, Thread

import psutil

from modules.utils import Waker, setup_logging, install_excepthooks, crash_summary, timing
from apps import APP_NAMES, load_app


def _read_launcher_file() -> str:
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


if __name__ == '__main__':
    process_id = os.getpid()
    psutil.Process(process_id).nice(psutil.HIGH_PRIORITY_CLASS)  # Prioritize over normal apps, below system processes
    # The GIL switch interval is the unit of time a thread waits for its turn at the interpreter.
    # 0.5 ms (2026-09) starved the pose runner's callback pipeline — its 2-slot result queue
    # overflowed ("Callback queue full") and pose recognition collapsed — but that predates the
    # vectorized filters, batched synth/text and lazy windows that shrank every burst. 2 ms is the
    # cautious middle: shorter waits for the render and reader threads at their deadlines.
    # Watchdogs: the pinned bar's Input, Output and Drops, and "Callback queue full" floods in the log — on
    # either regression, delete this line (5 ms default).
    sys.setswitchinterval(0.002)
    try:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TF32 tensor cores for faster matmul on Ampere+ GPUs
        torch.set_num_threads(1)  # a host copy wakes torch's CPU pool, and its threads then spin until the next
    except ImportError:
        pass

    parser: ArgumentParser = ArgumentParser()
    parser.add_argument('-app',     '--app',            type=str,   default=None, choices=APP_NAMES, help='app to launch (default: from .app_select.json or first app)')
    parser.add_argument('-sim',     '--simulation',     action='store_true',        help='use prerecorded video with camera')
    parser.add_argument('-ni',      '--no-interface',   action='store_true',        help='do not open the settings panel in an Edge window')
    parser.add_argument('-v',       '--verbose',        action='store_true',        help='enable verbose (DEBUG) console output')
    parser.add_argument('-timing',  '--timing',         type=float, default=0.0,    help='seconds of timing session: write a timing report to logs/, then quit (0 = off)')
    parser.add_argument('-warmup',  '--timing-warmup',  type=float, default=30.0,   help='seconds before the timing session starts')
    args, app_args = parser.parse_known_args()     # the rest are the app's own (`-app smile -h` lists them)
    if args.app is None:
        args.app = _read_launcher_file()   # its warnings go to stderr: the log file is named after the app
    log_file = setup_logging(verbose=args.verbose, name=args.app)
    install_excepthooks()

    logging.info("Starting  >>> %s <<<  pid: %s  simulation: %s", args.app, process_id, args.simulation)
    logging.info("Logging to: %s", log_file)
    logging.info(crash_summary())

    AppClass = load_app(args.app)
    if 'args' in signature(AppClass).parameters:
        app = AppClass(simulation=args.simulation, interface=not args.no_interface, args=app_args)
    elif app_args:
        parser.error(f"unrecognized arguments: {' '.join(app_args)} ({args.app} takes none of its own)")
    else:
        app = AppClass(simulation=args.simulation, interface=not args.no_interface)
    try:
        app.start()
    except Exception:
        # a model that cannot load, among others: the app stops as at its end, its cameras closed
        logging.exception("The app cannot start")
        try:
            app.stop()
        except Exception:
            logging.exception("The app did not stop cleanly")
        finally:
            os._exit(1)

    shutdown_event = Event()
    start_time = time.monotonic()

    def _heartbeat() -> None:
        while not shutdown_event.wait(60):
            elapsed = int(time.monotonic() - start_time)
            logging.debug("Heartbeat — running for %d min %d s", elapsed // 60, elapsed % 60)

    Thread(target=_heartbeat, daemon=True, name="heartbeat").start()

    timing_stop = Waker()

    def _timing_session() -> None:
        session = timing.run_session(args.timing_warmup, args.timing, timing_stop)
        if session is None:
            return
        stats, drops = session
        timing.write_report(log_file.parent, args.app, args.simulation, args.timing_warmup, args.timing, stats, drops)
        if app.is_running:
            app.stop()

    if args.timing > 0:
        if not args.simulation:
            logging.warning("Timing session without -sim: the report is not comparable to another run")
        Thread(target=_timing_session, daemon=True, name="timing").start()

    def signal_handler_exit(sig, frame) -> None:
        # runs on the main thread, inside the window loop: ending the loop stops the app (its exit callback)
        logging.info("Received interrupt signal, shutting down...")
        app.render.stop()

    signal(SIGINT, signal_handler_exit)

    app.render.run()            # the window loop on the main thread (GLFW's rule), until the windows close
    timing_stop.set()           # windows closed before the session's end: no report

    while not app.is_finished:
        shutdown_event.wait(0.01)

    # Hard exit required: GLFW does not release its main-thread context cleanly
    from os import _exit
    _exit(0)
