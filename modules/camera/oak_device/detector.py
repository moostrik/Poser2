"""What both OAKs' detectors and trackers run with: the detector's thresholds, as the PC detector has them, and the label
they track."""

from collections.abc import Callable
from typing import Any, Protocol

from modules.settings import Field

TRACKER_PERSON_LABEL: int = 0


class DetectorSettings(Protocol):
    """The detector's thresholds, the app's one set for the camera's detector and the PC's."""
    confidence: Field[float]
    overlap:    Field[float]

    @property
    def fields(self) -> dict[str, Field]: ...

    def bind(self, field: Field, callback: Callable[[Any], None]) -> None: ...

    def unbind(self, field: Field, callback: Callable[[Any], None]) -> None: ...
