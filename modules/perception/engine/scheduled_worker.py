"""A model worker that runs every n-th set: the settings of its turns, and whether a set is its turn."""

from typing import Generic, TypeVar

from modules.settings import Field

from .model_worker import Item, ModelWorker
from .model_worker_settings import ModelWorkerSettings


class ScheduledWorkerSettings(ModelWorkerSettings):
    """The settings of a model worker that takes turns."""

    interval: Field[int] = Field(1, min=1, max=8, description="Frames from one run to the next: 1 every frame, 2 every other")
    offset:   Field[int] = Field(0, min=0, max=7, description="Frames the turn is shifted, to alternate with another model")


ScheduledSettings = TypeVar('ScheduledSettings', bound=ScheduledWorkerSettings)


class ScheduledWorker(ModelWorker[Item, ScheduledSettings], Generic[Item, ScheduledSettings]):
    """A model worker that runs on the sets of its turn."""

    def is_due(self, index: int) -> bool:
        """Whether set `index`, by the perception stage's count, is its turn."""
        return (index + self.settings.offset) % self.settings.interval == 0
