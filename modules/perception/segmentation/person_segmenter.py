import logging
import os
import time
from typing import TypeAlias

import torch

from modules.pose import FrameDict
from modules.camera import StreamMeter, update_readout
from modules.utils import Broadcast, PerformanceTimer, Rect

from ..runner import Engine, ScheduledRunner, make_engine
from ..models import ModelCard, PersonSegmenterModel
from .. import crop
from .image import Image, ImageDict, ImageCallback
from .recurrent_state import RecurrentState
from .settings import PersonSegmenterSettings

logger = logging.getLogger(__name__)

CROP_ASPECT: float = 3 / 4                      # a crop's width over its height
STATE_INPUTS: tuple[str, ...] = ('r1i', 'r2i', 'r3i', 'r4i')
STATE_OUTPUTS: tuple[str, ...] = ('r1o', 'r2o', 'r3o', 'r4o')

Batch: TypeAlias = tuple[FrameDict | None, dict[int, float], list[int], list[float | None], list[torch.Tensor], list[Rect | None], torch.cuda.Event | None]     # poses (None: not run), capture times, ids, their births, crops, their boxes, their event


def crop_size(rows: int) -> tuple[int, int]:
    """The segmentation's crop (width, height) for a source of `rows` rows: its full height at 3:4, the largest a
    player can fill."""
    return round(rows * CROP_ASPECT), rows


def _without_masks(poses: FrameDict) -> ImageDict:
    """Each player's mask None, as a dropped batch hands them on."""
    return {track_id: Image(mask=None, foreground=None, timestamp=pose.timestamp) for track_id, pose in poses.items()}


class PersonSegmenter:
    """Person masks (Robust Video Matting) for the crops of a batch of poses, kept on the GPU, run by its runner
    (`ScheduledRunner`) on its own thread and stream.

    It takes every set of the crop step (its set callback) and answers every camera of it, with the set's capture
    times: the poses None for a set off its turn, none while not `enabled`, which has no masks to hold; both go through
    the queue too, so every set is answered in capture order. A single-slot queue: a batch still waiting when a newer one comes
    is dropped and counted. A dropped batch's poses go to the callbacks in its place with each player's mask None, as
    does a player whose crop is None (its image dropped, or past `max_batch`, which the crop step leaves out and counts); everything from the runner's thread. `crop_size` (width, height) is its crops' size,
    which it is warmed up at.

    Each player's memory is kept with the player's birth (its crop's `created_at`): a crop of another birth on the id
    starts from zero, a player without a crop keeps it, and an id no longer among a batch's poses lets it go.

    Its stream, `masks`, is metered per camera of each set it ran, one without players included, never a set off its
    turn or dropped, against the camera's rate over the runner's `interval`, on the app's tick; gray while not
    `enabled` and without the camera's rate.
    """

    def __init__(self, model: PersonSegmenterModel, settings: PersonSegmenterSettings,
                 max_players: int, crop_size: tuple[int, int], num_cams: int, requested_fps: float | None = None) -> None:
        self.settings: PersonSegmenterSettings = settings
        self.requested_fps: float | None = requested_fps
        self._meters: list[StreamMeter] = [StreamMeter(settings.masks, 'masks') for _ in range(num_cams)]
        self.runner: ScheduledRunner[Batch] = ScheduledRunner(self, settings.runner, "PersonSegmenter")
        self._stream: torch.cuda.Stream | None = None

        self.max_batch: int = min(max_players, 4)
        self.crop_size: tuple[int, int] = crop_size
        self.card: ModelCard = model.card
        self._engine: Engine = make_engine(settings.runner.runtime, settings.runner.model_file(self.card.name), self.max_batch)
        self._states: dict[int, RecurrentState] = {}    # per track id: each player's memory of the earlier frames
        self._zero_states: list[torch.Tensor] = []      # (1, C, h, w) per recurrent input at the network's size, for a new player
        self._reset_interval: int = settings.reset_interval
        self._batch_count: int = 0

        self._callbacks: Broadcast[[FrameDict | None, ImageDict, dict[int, float]]] = Broadcast(name="Segmentation mask")

        self._process_timer = PerformanceTimer(name="Segmentation", sample_count=1000, report_interval=100, color='cyan', omit_init=25)

    @property
    def is_ready(self) -> bool:
        return self.runner.is_ready

    def start(self) -> None:
        self.runner.start()

    def wait_ready(self) -> None:
        self.runner.wait_ready()

    def stop(self) -> None:
        self.runner.stop()

    def is_due(self, index: int) -> bool:
        return self.runner.is_due(index)

    def update(self, now: float) -> None:
        """The masks' readout at `now`, on the app's tick."""
        requested_fps: float = (self.requested_fps or 0.0) if self.settings.enabled else 0.0
        update_readout(self._meters, now, requested_fps / self.settings.runner.interval)

    def submit(self, poses: FrameDict | None, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The poses and their crops on the GPU, keyed by track id, with their set's capture times by camera, to run,
        None off its turn (a `crop.SetCallback`); the results go to the callbacks."""
        if poses is None:
            self.runner.put(0, (None, timestamps, [], [], [], [], None))
            return
        if not self.settings.enabled:       # off: no players, so the readers clear their masks and the memories go
            self.runner.put(0, ({}, timestamps, [], [], [], [], None))
            return

        track_ids: list[int] = []
        births: list[float | None] = []
        images: list[torch.Tensor] = []
        boxes: list[Rect | None] = []
        ready: torch.cuda.Event | None = None      # the crops' event, one for the batch
        for track_id in poses.keys():
            image: torch.Tensor | None = crops[track_id].crop if track_id in crops else None
            if image is not None:                   # None: its image was dropped
                track_ids.append(track_id)
                births.append(crops[track_id].created_at)
                images.append(image)
                boxes.append(crops[track_id].box)
                ready = crops[track_id].ready
        self.runner.put(0, (poses, timestamps, track_ids, births, images, boxes, ready))

    def add_segmentation_callback(self, callback: ImageCallback) -> None:
        self._callbacks.add_callback(callback)

    def remove_segmentation_callback(self, callback: ImageCallback) -> None:
        self._callbacks.remove_callback(callback)

    def _notify_callbacks(self, poses: FrameDict | None, images: ImageDict, timestamps: dict[int, float]) -> None:
        self._callbacks(poses, images, timestamps)

    def process(self, items: dict[int, Batch]) -> None:
        poses, timestamps, track_ids, births, images, boxes, ready = items[0]
        if poses is None:   # not run: the memories stay
            self._notify_callbacks(None, {}, timestamps)
            return
        self._keep_states(poses, track_ids, births)
        if not images:      # no players, or their images dropped: each player's mask None
            if not poses and self.settings.enabled:     # no players: a run
                self._meter(timestamps)
            self._notify_callbacks(poses, _without_masks(poses), timestamps)
            return

        # Every player's memory cleared each `reset_interval` batches, while `reset_enabled`
        self._batch_count += 1
        if self.settings.reset_enabled and self._batch_count % self._reset_interval == 0:
            self._states.clear()

        start: float = time.perf_counter()
        masks, foregrounds, written = self._infer(images, track_ids, births, ready)
        self._process_timer.add_time((time.perf_counter() - start) * 1000.0, report=self.runner.settings.verbose)

        results: ImageDict = _without_masks(poses)      # a player without a crop (its image dropped) stays None
        for i, track_id in enumerate(track_ids):
            if track_id in poses:
                results[track_id] = Image(mask=masks[i], foreground=foregrounds[i], timestamp=poses[track_id].timestamp,
                                           ready=written, box=boxes[i])
        self._meter(timestamps)
        self._notify_callbacks(poses, results, timestamps)

    def _meter(self, timestamps: dict[int, float]) -> None:
        """A set it ran, into each of its cameras' meters."""
        now: float = time.perf_counter()
        for cam_id, timestamp in timestamps.items():
            self._meters[cam_id].add(now, timestamp)

    def _keep_states(self, poses: FrameDict, track_ids: list[int], births: list[float | None]) -> None:
        """The memories this batch goes on from: an id no longer among the poses lets its memory go, a crop of another
        birth than its id's memory starts from zero; a player without a crop keeps its memory."""
        for track_id in [t for t in self._states if t not in poses]:
            del self._states[track_id]
        for track_id, birth in zip(track_ids, births):
            state: RecurrentState | None = self._states.get(track_id)
            if state is not None and state.created_at != birth:
                del self._states[track_id]

    def drop(self, key: int, item: Batch) -> None:
        """A dropped batch: each of its players' mask None."""
        poses, timestamps, *_ = item
        self._notify_callbacks(poses, {} if poses is None else _without_masks(poses), timestamps)

    def setup(self, stream: torch.cuda.Stream) -> None:
        self._stream = stream
        self._engine.setup(self._stream)
        width, height = self.crop_size
        dtype: torch.dtype = self._engine.dtype('src')
        with torch.cuda.stream(self._stream):
            self._zero_states = [torch.zeros((1, *self._engine.shape(name)[1:]), dtype=dtype, device='cuda') for name in STATE_INPUTS]
            warm_up = torch.zeros((3, height, width), dtype=torch.float32, device='cuda')
        self._infer([warm_up] * self.max_batch, list(range(self.max_batch)), [None] * self.max_batch, None)
        self._stream.synchronize()
        self._states.clear()
        logger.info(f"Segmentation: model ready: crops {width}x{height} {os.path.basename(self._engine.model_file)}")

    def _infer(self, images: list[torch.Tensor], track_ids: list[int], births: list[float | None],
               ready: torch.cuda.Event | None) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
        """The alpha matte (N, h, w) and the foreground (N, 3, h, w), the crops multiplied by it, for the crops (3, h, w)
        RGB in [0, 1] of the players `track_ids`, born at `births`, read once `ready` is recorded; and the event
        recorded after they are written. The model takes the crops at their size and gives the matte at it. Each
        player's recurrent state goes in with its crop and comes out for its next, kept with its birth."""
        assert self._stream is not None
        src_dtype: torch.dtype = self._engine.dtype('src')
        with torch.cuda.stream(self._stream):
            if ready is not None:
                self._stream.wait_event(ready)      # the crops are written on the crop stream
            for image in images:
                image.record_stream(self._stream)   # read here: not reused before this stream has run
            src: torch.Tensor = torch.stack(images, dim=0).to(src_dtype)
            inputs: dict[str, torch.Tensor] = {'src': src}
            for k, name in enumerate(STATE_INPUTS):
                sources = [self._states[t].tensors()[k] if t in self._states else self._zero_states[k] for t in track_ids]
                inputs[name] = torch.cat(sources, dim=0)
            outputs: dict[str, torch.Tensor] = self._engine.run(inputs)
            for i, t in enumerate(track_ids):
                self._states[t] = RecurrentState(births[i], *(outputs[name][i:i + 1] for name in STATE_OUTPUTS))
            mask: torch.Tensor = outputs['pha'].squeeze(1)
            foreground: torch.Tensor = src * mask.unsqueeze(1)
            written: torch.cuda.Event = torch.cuda.Event()
            written.record(self._stream)
        self._stream.synchronize()              # handed on written: its readers are outside the package
        return mask, foreground, written
