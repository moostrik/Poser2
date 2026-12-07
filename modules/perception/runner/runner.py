import logging
from threading import Event
from typing import Generic, Protocol, TypeVar

import torch

from modules.utils import Stage

from .settings import RunnerSettings, ScheduledRunnerSettings

logger = logging.getLogger(__name__)

Item = TypeVar('Item')


class RunnerModel(Protocol[Item]):
    """What a runner runs: a model's steps on the runner's stream, each on the runner's thread."""

    def setup(self, stream: torch.cuda.Stream) -> None:
        """Load the model on `stream` and warm it up, so no kernel is made while running."""
        ...

    def process(self, items: dict[int, Item]) -> None:
        """Run the model on the waiting items, by key, and hand the results on."""
        ...

    def drop(self, key: int, item: Item) -> None:
        """A dropped item's result handed on with its data None or NaN; a model without a result to hand on for it
        does nothing."""
        ...


class Runner(Generic[Item]):
    """A model on its own thread and CUDA stream, a stage of the data pipeline (`utils.Stage`) that runs the newest
    item waiting per key.

    `put` queues an item under a key: one key keeps a single slot (a batch of players), one per camera keeps each
    camera's newest image. A newer item drops the one still waiting under its key, and a run that raises drops its
    items; they are counted, and the dropped one goes to the model's `drop` in its place, which hands on its result
    with its data None or NaN, so what the model hands on stays in capture order. The thread makes the stream and sets
    the model up on it first (`setup`), then takes every waiting item and runs them (`process`, which hands its
    results on last). `start` returns at once, so models load side by side; `wait_ready` waits for the setup's end and
    raises its error, so an app that cannot load a model stops at start.
    """

    def __init__(self, model: RunnerModel[Item], settings: RunnerSettings, name: str) -> None:
        self.settings: RunnerSettings = settings
        self.name: str = name
        self._model: RunnerModel[Item] = model
        self._stream: torch.cuda.Stream | None = None      # made on the thread that runs the model, in `prepare`
        self._ready: Event = Event()
        self._setup_ended: Event = Event()                 # set or failed: `_setup_error` says which
        self._setup_error: Exception | None = None
        self._stage: Stage[tuple[int, Item]] = Stage(name, batch=self._run, drop=self._dropped, key=lambda entry: entry[0],
                                                     size=1, setup=self.prepare)

    @property
    def is_ready(self) -> bool:
        """The model is set up and the thread takes items."""
        return self._ready.is_set()

    @property
    def stream(self) -> torch.cuda.Stream | None:
        """The model's stream, once made."""
        return self._stream

    @property
    def dropped(self) -> int:
        """The items dropped so far."""
        return self._stage.dropped

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()
        self._ready.clear()
        self._setup_ended.clear()
        self._setup_error = None

    def wait_ready(self) -> None:
        """Wait until the model is set up, after `start`; a setup that failed raises its error here (the stage has
        logged it)."""
        self._setup_ended.wait()
        if self._setup_error is not None:
            raise RuntimeError(f"{self.name} cannot load its model: {self._setup_error}") from self._setup_error

    def settle(self) -> bool:
        """Wait until every item put so far is run or dropped; whether it settled."""
        return self._stage.settle()

    def put(self, key: int, item: Item) -> None:
        """An item to run; a newer one under `key` drops it."""
        self._stage.submit((key, item))

    def prepare(self) -> None:
        """The stream made and the model set up on it, on the calling thread: the runner's, or a caller's that runs
        the model itself without starting the thread."""
        try:
            self._stream = torch.cuda.Stream()
            self._model.setup(self._stream)
            self._ready.set()
        except Exception as error:
            self._setup_error = error
            raise
        finally:
            self._setup_ended.set()

    def _run(self, entries: list[tuple[int, Item]]) -> None:
        self._model.process(dict(entries))

    def _dropped(self, entry: tuple[int, Item]) -> None:
        self._model.drop(*entry)


class ScheduledRunner(Runner[Item], Generic[Item]):
    """A runner whose model runs on the sets of its turn."""

    def __init__(self, model: RunnerModel[Item], settings: ScheduledRunnerSettings, name: str) -> None:
        super().__init__(model, settings, name)
        self.settings: ScheduledRunnerSettings = settings

    def is_due(self, index: int) -> bool:
        """Whether set `index`, by the perception stage's count, is its turn."""
        return (index + self.settings.offset) % self.settings.interval == 0
