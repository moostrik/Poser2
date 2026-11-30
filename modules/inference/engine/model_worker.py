import logging
from abc import ABC, abstractmethod
from threading import Event
from typing import Generic, Protocol, TypeVar, cast

import torch

from modules.utils import Stage

from .model_worker_settings import ModelWorkerSettings

logger = logging.getLogger(__name__)

Item = TypeVar('Item')


class _Dropped(Protocol):
    """The monitor each worker's settings declare last, beside the base's fields, as read on an instance."""
    dropped: int        # items without a result: replaced by a newer one, or failed


Settings = TypeVar('Settings', bound=ModelWorkerSettings)       # with a `dropped` field


class ModelWorker(ABC, Generic[Item, Settings]):
    """A model on its own thread and CUDA stream, a stage of the data pipeline (`utils.Stage`) that runs the newest
    item waiting per key.

    `_put` queues an item under a key: one key keeps a single slot (a batch of players), one per camera keeps each
    camera's newest image. A newer item drops the one still waiting under its key, and a run that raises drops its
    items; they are counted in `settings.dropped`, and
    the dropped one goes to `_drop` in its place, which hands on its result with its data None or NaN, so what the
    worker hands on stays in capture order. The
    thread sets the model up first (`_setup`, on its stream), then takes every waiting item and runs them
    (`_process`, which hands its results on last). Each worker keeps its model's steps and its callbacks.
    """

    def __init__(self, settings: Settings, name: str) -> None:
        self.settings: Settings = settings
        self.name: str = name
        self._stream: torch.cuda.Stream | None = None      # made on the thread that runs the model, in `_prepare`
        self._ready: Event = Event()
        self._stage: Stage[tuple[int, Item]] = Stage(name, batch=self._run, drop=self._dropped, key=lambda entry: entry[0],
                                                     size=1, on_dropped=self._count_dropped, setup=self._prepare)

    @property
    def is_ready(self) -> bool:
        """The model is set up and its thread takes items."""
        return self._ready.is_set()

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()
        self._ready.clear()

    def _put(self, key: int, item: Item) -> None:
        """An item to run; a newer one under `key` drops it."""
        self._stage.submit((key, item))

    def _count_dropped(self, total: int) -> None:
        cast(_Dropped, self.settings).dropped = total       # a Field reads as its value

    def _prepare(self) -> None:
        """The stream made and the model set up on it, on the worker's thread."""
        self._stream = torch.cuda.Stream()
        self._setup()
        self._ready.set()

    def _run(self, entries: list[tuple[int, Item]]) -> None:
        self._process(dict(entries))

    def _dropped(self, entry: tuple[int, Item]) -> None:
        self._drop(*entry)

    @abstractmethod
    def _setup(self) -> None:
        """Load the model on `_stream` and warm it up, so no kernel is made while running."""

    @abstractmethod
    def _process(self, items: dict[int, Item]) -> None:
        """Run the model on the waiting items, by key, and hand the results on."""

    def _drop(self, key: int, item: Item) -> None:
        """A dropped item's result handed on with its data None or NaN, on the worker's thread; a worker without a
        result to hand on for it does nothing."""
