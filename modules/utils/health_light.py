"""HealthLight: the parts' verdicts combined into one light."""

import logging
from collections.abc import Sequence
from typing import Protocol

from .verdict import START_TIME, Verdict

logger = logging.getLogger(__name__)


class HealthPart(Protocol):
    """A part a light judges: its name, its verdict and why it is off ('' when it is not)."""
    @property
    def name(self) -> str: ...
    @property
    def health(self) -> Verdict: ...
    @property
    def reason(self) -> str: ...


class HealthLight:
    """The worst part's verdict, gray counted as green; gray for `START_TIME` after the first update, as a part takes
    seconds to start; one log line as a part turns worse; and each part that is off with its reason. `name` is the
    light's, as the log names it. It holds no settings: its owner writes `health` and `reason` into its own."""

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.health: Verdict = Verdict.GREY
        self.reason: str = ''
        self._healths: list[Verdict] = []      # each part's at the last update
        self._started: float | None = None

    def update(self, now: float, parts: Sequence[HealthPart]) -> None:
        """The light from the parts at `now` (s, perf_counter); the same parts, in the same order, at every update."""
        if self._started is None:
            self._started = now
        if now - self._started < START_TIME:
            return
        if len(self._healths) != len(parts):
            self._healths = [Verdict.GREEN] * len(parts)
        for index, part in enumerate(parts):
            if part.health > max(self._healths[index], Verdict.GREEN):
                logger.warning("%s health: %s: %s", self.name, part.name, part.reason)
            self._healths[index] = part.health
        self.reason = '; '.join(f'{part.name}: {part.reason}' for part in parts if part.health > Verdict.GREEN)
        self.health = max([Verdict.GREEN, *self._healths])
