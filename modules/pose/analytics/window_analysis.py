"""The thread the window analytics share: the newest windows in, a result out to the callbacks."""

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, cast

from modules.utils import Broadcast, PerformanceTimer

from ..features import LeaderScore, NormalizedScalarFeature, Similarity
from ..frame import FeatureWindowDict, FrameWindowDict

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SimilarityResult:
    """Output of WindowSimilarity / WindowCorrelation, held into the frames by SimilarityResultHold."""
    similarity: dict[int, Similarity]
    leader_score: dict[int, LeaderScore]


class JointAggregator(NormalizedScalarFeature):
    """Per-joint values as a feature, so NormalizedScalarFeature's aggregation methods (mean, harmonic
    mean, …) apply to them. Configured once with the joint count (class-level, idempotent)."""
    _joint_enum: type[IntEnum] | None = None

    @classmethod
    def enum(cls) -> type[IntEnum]:
        if cls._joint_enum is None:
            raise RuntimeError("JointAggregator not configured")
        return cls._joint_enum

    @classmethod
    def configure(cls, num_joints: int) -> None:
        """Configure the aggregator with the number of joints."""
        if cls._joint_enum is None:
            cls._joint_enum = cast(type[IntEnum], IntEnum("JointIndex", {f"J{i}": i for i in range(num_joints)}))


class WindowAnalysis(ABC):
    """A pairwise analysis of the players' windows on its own thread.

    ``submit`` takes a stage's windows and keeps only the newest: the thread works on what is there when it
    is free, so a slow analysis skips windows and never queues them. Each result goes to the callbacks, on the
    analysis' thread. Its settings have ``input_frequency``, ``enabled`` and ``verbose``."""

    def __init__(self, settings: Any, max_players: int, name: str, color: str) -> None:
        self.settings = settings
        self.max_players: int = max_players     # the players tracked at most: each result row is this wide
        self._thread = threading.Thread(target=self.run, daemon=True, name=name.strip())
        self._stop_event = threading.Event()
        self._input_lock = threading.Lock()
        self._inputs: tuple[FeatureWindowDict, ...] = ()
        self._update_event = threading.Event()
        self._callbacks: Broadcast[[SimilarityResult]] = Broadcast(name=f"{name.strip()} result")
        self.Timer: PerformanceTimer = PerformanceTimer(name=name, sample_count=200, report_interval=100, color=color, omit_init=0)

    def start(self) -> None:
        """Start the analysis' thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the analysis' thread."""
        self._stop_event.set()
        self._update_event.set()          # wake the thread so it sees the stop

    def frames(self, duration: float) -> int:
        """The frames that ``duration`` seconds of poses hold at their rate, at least one."""
        return max(1, round(duration * self.settings.input_frequency))

    def add_similarity_callback(self, callback: Callable[[SimilarityResult], None]) -> None:
        self._callbacks.add_callback(callback)

    def submit(self, all_windows: FrameWindowDict) -> None:
        """Take a stage's windows, {feature: {track_id: FeatureWindow}}, for the next round."""
        if not self.settings.enabled:
            return
        inputs = self._select(all_windows)
        with self._input_lock:
            self._inputs = inputs
            self._update_event.set()

    def run(self) -> None:
        """The thread's loop: the newest windows, one result."""
        while not self._stop_event.is_set():
            self._update_event.wait()
            if self._stop_event.is_set():
                break
            self._update_event.clear()
            try:
                with self._input_lock:
                    inputs = self._inputs
                start: float = time.perf_counter()
                similarity, leader_score = self._analyse(inputs)
                self.Timer.add_time((time.perf_counter() - start) * 1000.0, self.settings.verbose)
                self._callbacks(SimilarityResult(similarity, leader_score))
            except Exception:
                logger.exception("%s: error processing the windows", self._thread.name)

    @abstractmethod
    def _select(self, all_windows: FrameWindowDict) -> tuple[FeatureWindowDict, ...]:
        """The features' windows this analysis reads."""

    @abstractmethod
    def _analyse(self, inputs: tuple[FeatureWindowDict, ...]) -> tuple[dict[int, Similarity], dict[int, LeaderScore]]:
        """The players' similarity and leader score rows from the windows ``_select`` picked."""
