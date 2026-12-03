"""PoseRecorder: records a stage's poses to chunked HDF5 files (`frame_io`).

A recording is `start(folder)`, a `cut(timestamp)` at each chunk boundary and `stop()`. They have two callers: the
recorder's own buttons, with a folder of its own and a cut after the newest capture it has seen, and another recorder
it records with, which hands its folder, the capture time of each of its cuts and its stop. The caller that started a
recording cuts and stops it.

An entry is the poses of one set, and goes by its newest capture time: it is in the chunk before a cut when that is
not after the cut. An entry without poses goes by when it came. Poses come after their capture, so a cut waits for the
first entry captured after it, at most until the next cut or the stop, and then divides the entries it holds.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .frame_io import write_chunk
from .settings import PoseRecorderSettings

if TYPE_CHECKING:
    from ..frame import FrameDict
    from ..features import BaseFeature

import logging
logger = logging.getLogger(__name__)

MAX_ENTRIES: int = 50_000       # the entries held for the chunks not written yet


def make_folder_name(name: str = "") -> str:
    folder = time.strftime("%Y%m%d-%H%M%S")
    if name:
        folder += f"_{name}"
    return folder


def make_file_name(prefix: str, chunk: int, suffix: str) -> str:
    return f"{prefix}_{chunk:03d}{suffix}"


@dataclass(frozen=True)
class _Entry:
    """The poses of one set, with when they came."""
    arrival: float
    frames: FrameDict

    @property
    def captured(self) -> float | None:
        """The poses' newest capture time; None without poses."""
        return max((frame.timestamp for frame in self.frames.values()), default=None)

    @property
    def time(self) -> float:
        captured: float | None = self.captured
        return captured if captured is not None else self.arrival


@dataclass(frozen=True)
class _Cut:
    timestamp: float


@dataclass
class _Recording:
    """One recording: its folder, who started it, what its thread has still to take and what it holds."""
    folder: Path
    started: float                                  # on perf_counter
    by_button: bool
    inbox: queue.Queue[_Entry | _Cut | None] = field(default_factory=queue.Queue)     # None: the recording's end
    newest: float = float('-inf')                   # the newest time of an entry that came
    thread: threading.Thread | None = None
    entries: list[_Entry] = field(default_factory=list)     # its thread's, as the three below
    waiting_cut: float | None = None
    chunk: int = 0
    chunk_start: float = 0.0
    full: bool = False


class PoseRecorder:
    """See the module docstring."""

    def __init__(self, settings: PoseRecorderSettings, data_path: str = "",
                 called: Callable[[], bool] = lambda: False) -> None:
        """`called`: whether another recorder starts this one, asked when the start button is pressed: the button then
        does nothing."""
        self.settings = settings
        self.data_path: str = data_path
        self._called: Callable[[], bool] = called
        self._lock: threading.Lock = threading.Lock()
        self._recording: _Recording | None = None

        settings.bind(PoseRecorderSettings.start, self._on_start)
        settings.bind(PoseRecorderSettings.stop, self._on_stop)
        settings.bind(PoseRecorderSettings.split, self._on_split)
        settings.bind(PoseRecorderSettings.enabled, self._on_enabled)

    def close(self) -> None:
        """End a running recording, writing its chunk, and stop following the settings."""
        self.settings.unbind(PoseRecorderSettings.start, self._on_start)
        self.settings.unbind(PoseRecorderSettings.stop, self._on_stop)
        self.settings.unbind(PoseRecorderSettings.split, self._on_split)
        self.settings.unbind(PoseRecorderSettings.enabled, self._on_enabled)
        self._end()

    # ── The recording ────────────────────────────────────────────────────

    @property
    def recording(self) -> bool:
        """Whether a recording runs."""
        with self._lock:
            return self._recording is not None

    def start(self, folder: Path, by_button: bool = False) -> None:
        """Start a recording into `folder`, with the recorder enabled; one that runs goes on."""
        if not self.settings.enabled:
            return
        folder.mkdir(parents=True, exist_ok=True)
        started: float = time.perf_counter()
        recording = _Recording(folder, started, by_button, chunk_start=started)
        with self._lock:
            if self._recording is not None:
                logger.warning("The pose recorder is recording to %s already: not started in %s", self._recording.folder, folder)
                return
            recording.thread = threading.Thread(target=self._run, args=(recording,), daemon=True, name="PoseRecorder")
            recording.thread.start()
            self._recording = recording
        self.settings.recording = True
        logger.info("PoseRecorder started to %s", folder)

    def cut(self, timestamp: float, by_button: bool = False) -> None:
        """End the chunk with the entries captured up to `timestamp`; the rest open the next."""
        with self._lock:
            if self._recording is not None and self._recording.by_button == by_button:
                self._recording.inbox.put(_Cut(timestamp))

    def stop(self, by_button: bool = False) -> None:
        """End the recording, its last chunk written on return."""
        with self._lock:
            mine: bool = self._recording is not None and self._recording.by_button == by_button
        if mine:
            self._end()

    def _end(self) -> None:
        """End the recording that runs, whoever started it."""
        with self._lock:
            recording, self._recording = self._recording, None
            if recording is None:
                return
            recording.inbox.put(None)
        assert recording.thread is not None
        recording.thread.join()
        self.settings.recording = False
        logger.info("PoseRecorder stopped")

    def submit_frames(self, stage: int, frame_dict: FrameDict) -> None:
        """A frames callback: an entry of the settings' stage, while recording."""
        if stage != self.settings.stage:
            return
        entry = _Entry(time.perf_counter(), dict(frame_dict))      # the one clock, as the frames' own stamps
        with self._lock:
            if self._recording is not None:
                self._recording.newest = max(self._recording.newest, entry.time)
                self._recording.inbox.put(entry)

    # ── Settings callbacks ───────────────────────────────────────────────

    def _on_enabled(self, value: bool) -> None:
        if not value:
            self._end()

    def _on_start(self, _=None) -> None:
        with self._lock:
            running: bool = self._recording is not None
        if running or self._called():
            return
        self.start(Path(self.data_path) / self.settings.output_path / make_folder_name(self.settings.name), by_button=True)

    def _on_stop(self, _=None) -> None:
        self.stop(by_button=True)

    def _on_split(self, _=None) -> None:
        with self._lock:
            newest: float | None = self._recording.newest if self._recording is not None else None
        if newest is not None:
            self.cut(newest, by_button=True)

    # ── The recording's thread ───────────────────────────────────────────

    def _run(self, recording: _Recording) -> None:
        while True:
            item = recording.inbox.get()
            try:
                if item is None:
                    self._finish(recording)
                elif isinstance(item, _Cut):
                    self._take_cut(recording, item.timestamp)
                else:
                    self._take_entry(recording, item)
            except Exception:
                logger.exception("PoseRecorder error")
            if item is None:
                break

    def _take_entry(self, recording: _Recording, entry: _Entry) -> None:
        if len(recording.entries) >= MAX_ENTRIES:
            if not recording.full:
                recording.full = True
                logger.warning("PoseRecorder holds %d entries: dropping what comes", MAX_ENTRIES)
            return
        recording.entries.append(entry)
        if recording.waiting_cut is not None and _after(entry, recording.waiting_cut):
            self._divide(recording)

    def _take_cut(self, recording: _Recording, timestamp: float) -> None:
        if recording.waiting_cut is not None:
            self._divide(recording)
        recording.waiting_cut = timestamp
        if any(_after(entry, timestamp) for entry in recording.entries):
            self._divide(recording)

    def _finish(self, recording: _Recording) -> None:
        if recording.waiting_cut is not None:
            self._divide(recording)
        self._write(recording, recording.entries)

    def _divide(self, recording: _Recording) -> None:
        """Write the chunk the waiting cut ends, and hold the entries after it for the next."""
        cut: float | None = recording.waiting_cut
        assert cut is not None
        entries: list[_Entry] = recording.entries
        end: int = next((i for i, entry in enumerate(entries) if _after(entry, cut)), len(entries))
        while end > 0 and entries[end - 1].captured is None and entries[end - 1].arrival > cut:
            end -= 1
        recording.waiting_cut = None
        recording.entries = entries[end:]
        recording.full = False
        try:
            self._write(recording, entries[:end])
        finally:
            recording.chunk += 1
            recording.chunk_start = cut

    def _write(self, recording: _Recording, entries: list[_Entry]) -> None:
        from ..features import FEATURE_CLASS
        feature_types: list[type[BaseFeature]] = [FEATURE_CLASS[f] for f in self.settings.features]
        if not entries or not feature_types:
            return
        path = recording.folder / make_file_name("pose", recording.chunk, ".h5")
        try:
            write_chunk(path, [(entry.arrival, entry.frames) for entry in entries], recording.started, recording.chunk_start,
                        recording.chunk, feature_types)
            logger.debug("PoseRecorder wrote %s (%d entries)", path.name, len(entries))
        except Exception:
            logger.exception("PoseRecorder failed to write %s", path)


def _after(entry: _Entry, cut: float) -> bool:
    """The entry has poses, captured after the cut."""
    captured: float | None = entry.captured
    return captured is not None and captured > cut
