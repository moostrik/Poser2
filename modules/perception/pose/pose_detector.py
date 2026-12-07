import logging
import os
import time
from typing import TypeAlias

import numpy as np
import torch

from modules.pose import Points2D, replace, FrameDict, decode_simcc
from modules.camera import StreamMeter, update_readout
from modules.utils import PerformanceTimer

from ..runner import Engine, ScheduledRunner, make_engine
from ..models import ModelCard, PoseDetectorModel
from .. import crop
from .missing_points import without_points
from .pose_set import PoseSetCallbackMixin
from .settings import PoseDetectorSettings

logger = logging.getLogger(__name__)

# ImageNet normalization (RGB), for inputs in [0, 1]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

Batch: TypeAlias = tuple[FrameDict | None, dict[int, float], list[int], list[torch.Tensor], torch.cuda.Event | None]     # poses (None: not its turn), capture times, ids, crops, their event


def _all_without_points(poses: FrameDict) -> FrameDict:
    return {track_id: without_points(frame) for track_id, frame in poses.items()}


class PoseDetector(PoseSetCallbackMixin):
    """2D pose points (RTMPose) for the crops of a batch of poses, run by its runner (`ScheduledRunner`) on its own
    thread and stream.

    A single-slot queue: a batch still waiting when a newer one comes is dropped and counted,
    and its poses go to the callbacks without points (NaN, score 0.0), from the runner's thread in their place, as do
    the poses of a batch without crops (a set dropped before the model, or a player past `max_batch`, which the crop step
    leaves out and counts). A set off its turn (its poses None) goes through the queue too
    and on as None, so every set is answered in capture order.

    Its stream, `poses`, is metered per camera of each set it ran, one without players included, never a set off its
    turn or dropped, against the camera's rate over the runner's `interval`, on the app's tick; gray without the
    camera's rate.
    """

    def __init__(self, model: PoseDetectorModel, settings: PoseDetectorSettings, max_players: int, num_cams: int,
                 requested_fps: float | None = None) -> None:
        PoseSetCallbackMixin.__init__(self)
        self.settings: PoseDetectorSettings = settings
        self.requested_fps: float | None = requested_fps
        self._meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in range(num_cams)]
        self.runner: ScheduledRunner[Batch] = ScheduledRunner(self, settings.runner, "PoseDetector")
        self._stream: torch.cuda.Stream | None = None

        self.max_batch: int = min(max_players, 8)
        self.card: ModelCard = model.card
        self._model_size: tuple[int, int] = (self.card.width, self.card.height)
        self._engine: Engine = make_engine(settings.runner.runtime, settings.runner.model_file(self.card.name), self.max_batch)
        self._mean: torch.Tensor
        self._std: torch.Tensor

        self._process_timer = PerformanceTimer(name="Pose Detection", sample_count=1000, report_interval=100, color='yellow', omit_init=25)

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
        """The poses' readout at `now`, on the app's tick."""
        update_readout(self._meters, now, (self.requested_fps or 0.0) / self.settings.runner.interval)

    def submit(self, poses: FrameDict | None, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The poses and their crops on the GPU, keyed by track id, with their set's capture times by camera, to run,
        None off its turn; the results go to the callbacks (a `crop.SetCallback`)."""
        if poses is None:
            self.runner.put(0, (None, timestamps, [], [], None))
            return
        track_ids: list[int] = []
        images: list[torch.Tensor] = []
        ready: torch.cuda.Event | None = None      # the crops' event, one for the batch
        for track_id in poses.keys():
            image: torch.Tensor | None = crops[track_id].crop if track_id in crops else None
            if image is not None:                   # None: its image was dropped
                track_ids.append(track_id)
                images.append(image)
                ready = crops[track_id].ready

        self.runner.put(0, (poses, timestamps, track_ids, images, ready))

    def process(self, items: dict[int, Batch]) -> None:
        poses, timestamps, track_ids, images, ready = items[0]
        if poses is None:
            self._notify_pose_set_callbacks(None, timestamps)
            return
        if not images:      # no players, or a set dropped before the model
            if not poses:   # no players: a run
                self._meter(timestamps)
            self._notify_pose_set_callbacks(_all_without_points(poses), timestamps)
            return

        start: float = time.perf_counter()
        simcc_x, simcc_y = self._infer(images, ready)
        keypoints, scores = decode_simcc(simcc_x, simcc_y)
        keypoints[:, :, 0] /= self._model_size[0]
        keypoints[:, :, 1] /= self._model_size[1]
        self._process_timer.add_time((time.perf_counter() - start) * 1000.0, report=self.runner.settings.verbose)

        results: FrameDict = _all_without_points(poses)        # a player without a crop (its image dropped) stays NaN
        for i, track_id in enumerate(track_ids):
            if i < len(keypoints) and track_id in poses:
                results[track_id] = replace(poses[track_id], {Points2D: Points2D(values=keypoints[i], scores=scores[i])})
        self._meter(timestamps)
        self._notify_pose_set_callbacks(results, timestamps)

    def _meter(self, timestamps: dict[int, float]) -> None:
        """A set it ran, into each of its cameras' meters."""
        now: float = time.perf_counter()
        for cam_id, timestamp in timestamps.items():
            self._meters[cam_id].add(now, timestamp)

    def drop(self, key: int, item: Batch) -> None:
        """A dropped batch: its poses without points."""
        poses, timestamps, *_ = item
        self._notify_pose_set_callbacks(None if poses is None else _all_without_points(poses), timestamps)

    def setup(self, stream: torch.cuda.Stream) -> None:
        self._stream = stream
        self._engine.setup(self._stream)
        dtype: torch.dtype = self._engine.dtype(self._engine.input_names[0])
        with torch.cuda.stream(self._stream):
            self._mean = IMAGENET_MEAN.to(device='cuda', dtype=dtype)
            self._std = IMAGENET_STD.to(device='cuda', dtype=dtype)
            warm_up = torch.zeros((3, self._model_size[1], self._model_size[0]), dtype=torch.float32, device='cuda')
        self._infer([warm_up] * self.max_batch, None)
        width, height = self._model_size
        logger.info(f"Pose model ready: {width}x{height} {os.path.basename(self._engine.model_file)}")

    def _infer(self, images: list[torch.Tensor], ready: torch.cuda.Event | None) -> tuple[np.ndarray, np.ndarray]:
        """RTMPose's SimCC outputs (N, K, W) and (N, K, H) for the crops (3, h, w) RGB in [0, 1], read once `ready`
        is recorded: the crops resized to the model's input if they differ, normalized as ImageNet, run, and copied
        back to the CPU."""
        assert self._stream is not None
        width, height = self._model_size
        with torch.cuda.stream(self._stream):
            if ready is not None:
                self._stream.wait_event(ready)      # the crops are written on the crop stream
            for image in images:
                image.record_stream(self._stream)   # read here: not reused before this stream has run
            batch: torch.Tensor = torch.stack(images, dim=0).to(self._mean.dtype)
            if batch.shape[2] != height or batch.shape[3] != width:
                batch = torch.nn.functional.interpolate(batch, size=(height, width), mode='bilinear', align_corners=False)
            batch = (batch - self._mean) / self._std
            outputs: dict[str, torch.Tensor] = self._engine.run({self._engine.input_names[0]: batch})
        self._stream.synchronize()
        simcc_x, simcc_y = (outputs[name] for name in self._engine.output_names)
        return simcc_x.float().cpu().numpy(), simcc_y.float().cpu().numpy()
