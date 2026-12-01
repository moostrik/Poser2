"""PerceptionFrameJoin: a join, one camera moment's image and the results of it that its app runs, brought together as a
`PerceptionFrame` (PERCEPTION.md, *The perception frame join*).

The join is made with the result types its app joins (`Depth`, `Poses`, `Masks`, `Crops`); a frame holds only items of
its own moment. They arrive on their own threads at their own times, each stamped with its image's capture time, and
are matched by it: the parts of one capture carry one stamp. A moment waits, with no timer, for each item it needs:
its depth where the app has depth, and each model's result where the models were asked for the image (`expect`, the
crop step's asked callback). An item is in when it comes, whatever it holds (a result dropped before carries its data None or NaN), and
taken as never coming once a later item of its stream came; a moment whose ask has not come waits for it. A stage that
stopped holds a moment until `KEPT` newer ones wait behind it, the one bound on a wait. A result not asked or not come
is left out of the frame. The frames go out in capture order, each camera's.

The submits queue what they take for the join's own thread (`utils.Stage`): at most `KEPT` of a stream per camera, the
oldest dropped beyond that and counted; a dropped result is matched in its place with its data None or
NaN (`PerceptionResult.dropped`), a dropped image leaves its moment out. An item before `start` is an error; one after
`stop` is let go. Each frame's latency per item, from its capture to the item's arrival at the join, shows on the panel
(`depth_latency`, `pose_latency`, `mask_latency`, `crop_latency`). An item whose counterpart never came is not
counted: that was lost upstream, where it is counted.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Any, Callable

from modules.pose import FrameDict, has_points
from modules.settings import BaseSettings, Field, Pinned, Widget
from modules.utils import FPS, Broadcast, CaptureStream, Latency, Stage, on_target

from .perception_frame import Crops, Depth, PerceptionFrame, PerceptionFrameCallback, PerceptionResult, Masks, Poses
from .preprocessing import GpuImage

logger = logging.getLogger(__name__)

KEPT: int = 8       # moments of each stream kept and queued per camera: depth trails its image by about one


class PerceptionFrameJoinSettings(BaseSettings):
    """Configuration for PerceptionFrameJoin: the rate its frames are to come at, and its monitors."""
    fps:           Field[float] = Field(30.0, access=Field.INIT, visible=False, description="The cameras' frame rate (fps)")
    avg_fps:       Field[int]   = Field(0, access=Field.READ, label="Perception frames", description="Perception frames, the slowest camera: average / 1% low (fps)")
    low_fps:       Field[int]   = Field(0, access=Field.READ, joined=True, description="Perception frames, the slowest camera's 1% low (fps)")
    perception:    Field[bool]  = Field(False, access=Field.READ, pinned=Pinned.MAIN, widget=Widget.status, options=avg_fps, target=fps,
                                        description="Perception frames: average / 1% low (fps), against the cameras' rate")
    pose_set_latency: Field[int] = Field(0, access=Field.READ, pinned=Pinned.LATENCY, label="Poses",
                                         description="Frame capture to its poses, the worst camera: average / 99th percentile (ms)")
    pose_set_latency_p99: Field[int] = Field(0, access=Field.READ, joined=True,
                                             description="Frame capture to its poses, the worst camera's 99th percentile (ms)")
    latency:       Field[int]   = Field(0, access=Field.READ, pinned=Pinned.LATENCY, label="Perception frames",
                                        description="Frame capture to the perception frame, the worst camera: average / 99th percentile (ms)")
    latency_p99:   Field[int]   = Field(0, access=Field.READ, joined=True,
                                        description="Frame capture to the perception frame, the worst camera's 99th percentile (ms)")
    depth_latency: Field[float] = Field(0.0, access=Field.READ, description="The last frame's depth, from its capture to the join (ms)")
    pose_latency:  Field[float] = Field(0.0, access=Field.READ, description="The last frame's poses, from its capture to the join (ms)")
    mask_latency:  Field[float] = Field(0.0, access=Field.READ, description="The last frame's masks, from its capture to the join (ms)")
    crop_latency:  Field[float] = Field(0.0, access=Field.READ, description="The last frame's crops, from its capture to the join (ms)")


LATENCIES: dict[type[PerceptionResult], str] = {Depth: 'depth_latency', Poses: 'pose_latency', Masks: 'mask_latency',
                                               Crops: 'crop_latency'}


class _ItemKind(IntEnum):
    """What an item in the join's inbox is."""
    IMAGE = 0
    RESULT = auto()     # a PerceptionResult of one of the join's types
    ASKED = auto()      # (timestamp, whether the models were asked for the camera's image)


@dataclass(frozen=True)
class _Item:
    kind: _ItemKind
    cam_id: int
    value: Any
    arrival: float      # perf_counter, when it was submitted

    @property
    def stream(self) -> tuple[_ItemKind, int, type | None]:
        return self.kind, self.cam_id, type(self.value) if self.kind == _ItemKind.RESULT else None


class PerceptionFrameJoin:
    """See the module docstring. Feed it with `submit_image` (the uploader's finished image callback), `submit` (each
    result: `Depth.of` the uploader's depth, `Poses.by_camera` a pipeline stage's poses, `Masks.by_camera` the
    segmentation's masks, `Crops.by_camera` the crop step's finished crops) and `expect` (the crop step's asked
    callback)."""

    def __init__(self, settings: PerceptionFrameJoinSettings, results: tuple[type[PerceptionResult], ...]) -> None:
        self.settings: PerceptionFrameJoinSettings = settings
        self._has_depth: bool = Depth in results
        self._asked: tuple[type[PerceptionResult], ...] = tuple(kind for kind in results if kind is not Depth)
        # The join's own, on its thread: each stream's items by capture time, with their arrival
        self._images: dict[int, CaptureStream[GpuImage]] = defaultdict(lambda: CaptureStream(KEPT))
        self._results: dict[type[PerceptionResult], dict[int, CaptureStream[tuple[PerceptionResult, float]]]] = {
            kind: defaultdict(lambda: CaptureStream(KEPT)) for kind in results}
        self._asks: dict[int, CaptureStream[bool]] = defaultdict(lambda: CaptureStream(KEPT))
        self._last: dict[int, float] = {}               # the capture time of each camera's last frame
        self._rates: dict[int, FPS] = defaultdict(FPS)              # each camera's frames handed on
        self._latencies: dict[int, Latency] = defaultdict(Latency)  # their time since the capture
        self._pose_set_latencies: dict[int, Latency] = defaultdict(Latency)     # each camera's, of its pose sets with points
        self._latency_callbacks: Broadcast[[float, float]] = Broadcast(name="perception frame latency")
        self._callbacks: Broadcast[[PerceptionFrame]] = Broadcast(name="perception frame")
        self._stage: Stage[_Item] = Stage('PerceptionFrameJoin', job=self._take, drop=self._dropped,
                                          key=lambda item: item.stream, size=KEPT)

    def add_frame_callback(self, callback: PerceptionFrameCallback) -> None:
        self._callbacks.add_callback(callback)

    def add_latency_callback(self, callback: Callable[[float, float], None]) -> None:
        """Each frame's latency (ms) and when it was handed on (perf_counter), after the frame callbacks."""
        self._latency_callbacks.add_callback(callback)

    # ── Lifecycle ──────────────────────────────────────────────────────

    def start(self) -> None:
        self._stage.start()

    def stop(self) -> None:
        self._stage.stop()

    def settle(self) -> None:
        """Return once every item submitted before is matched and its frame, if complete, handed on."""
        self._stage.settle()

    def update(self, now: float) -> None:
        """The rate of the frames at `now`, the slowest camera's, and their latency, the worst camera's, into the
        monitors, on the app's tick."""
        rates: list[FPS] = list(self._rates.values())
        average: float = min((rate.get_rate_average(now) for rate in rates), default=0.0)
        low: float = min((rate.get_rate_low(now) for rate in rates), default=0.0)
        self.settings.avg_fps, self.settings.low_fps = round(average), round(low)
        self.settings.perception = on_target(average, low, self.settings.fps)
        pose_sets: list[Latency] = list(self._pose_set_latencies.values())
        self.settings.pose_set_latency = round(max((latency.get_average(now) for latency in pose_sets), default=0.0))
        self.settings.pose_set_latency_p99 = round(max((latency.get_percentile_99(now) for latency in pose_sets), default=0.0))
        latencies: list[Latency] = list(self._latencies.values())
        self.settings.latency = round(max((latency.get_average(now) for latency in latencies), default=0.0))
        self.settings.latency_p99 = round(max((latency.get_percentile_99(now) for latency in latencies), default=0.0))

    def submit_pose_set(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        """A producer's pose set, handed on now (a `PoseSetCallback`), for the poses' latency alone: no frame waits for it.
        A camera without points in it adds none."""
        now: float = time.perf_counter()
        for cam_id in {pose.cam_id for pose in poses.values() if has_points(pose)} & timestamps.keys():
            self._pose_set_latencies[cam_id].add(now, timestamps[cam_id])

    # ── Inputs: each queues and returns ────────────────────────────────

    def submit_image(self, image: GpuImage) -> None:
        """An uploaded color image (the uploader's callback, the uploader's thread)."""
        self._stage.submit(_Item(_ItemKind.IMAGE, image.cam_id, image, time.perf_counter()))

    def submit(self, *results: PerceptionResult) -> None:
        """Results of the join's types, each stamped with its image's capture time; a type it was not made with is an
        error."""
        for result in results:
            if type(result) not in self._results:
                raise ValueError(f"PerceptionFrameJoin: not made with {type(result).__name__}")
            self._stage.submit(_Item(_ItemKind.RESULT, result.cam_id, result, time.perf_counter()))

    def expect(self, cam_id: int, timestamp: float, asked: bool) -> None:
        """Whether the models were asked for the camera's image captured at `timestamp` (the crop step's asked
        callback): a moment whose models were not asked waits for no model's result."""
        self._stage.submit(_Item(_ItemKind.ASKED, cam_id, (timestamp, asked), time.perf_counter()))

    # ── Matching, on the join's thread ─────────────────────────────────

    def _dropped(self, item: _Item) -> None:
        """An item dropped in the inbox: a result goes on in its place with its data None or NaN; a dropped image leaves
        its moment out, and an ask is taken as asked."""
        if item.kind == _ItemKind.RESULT:
            result: PerceptionResult = item.value
            self._take(_Item(_ItemKind.RESULT, item.cam_id, result.dropped(), item.arrival))
        elif item.kind == _ItemKind.ASKED:
            self._take(_Item(_ItemKind.ASKED, item.cam_id, (item.value[0], True), item.arrival))

    def _take(self, item: _Item) -> None:
        cam_id: int = item.cam_id
        if item.kind == _ItemKind.IMAGE:
            self._images[cam_id].add(item.value.timestamp, item.value)
        elif item.kind == _ItemKind.RESULT:
            self._results[type(item.value)][cam_id].add(item.value.timestamp, (item.value, item.arrival))
        else:
            self._asks[cam_id].add(*item.value)
        self._emit(self._match(cam_id))

    def _moments(self, cam_id: int) -> list[tuple[float, GpuImage]]:
        """This camera's images newer than its last frame, oldest first, each at its moment's capture time."""
        last: float = self._last.get(cam_id, float('-inf'))
        return [(t, image) for t, image in self._images[cam_id] if t > last]

    def _settled(self, kind: type[PerceptionResult], cam_id: int, timestamp: float) -> bool:
        """Whether the moment's item of `kind` is in, whatever it holds, or never comes: a later one of its stream came."""
        stream: CaptureStream[tuple[PerceptionResult, float]] = self._results[kind][cam_id]
        if stream.at(timestamp) is not None:
            return True
        return any(t > timestamp for t, _ in stream)

    def _ready(self, cam_id: int, timestamp: float) -> bool:
        """Whether the moment has every item it needs, or knows the rest never come."""
        if self._has_depth and not self._settled(Depth, cam_id, timestamp):
            return False
        if not self._asked:
            return True
        asked: bool | None = self._asks[cam_id].at(timestamp)
        if asked is None:
            return False                # the crop step has not said yet whether the models run on it
        return not asked or all(self._settled(kind, cam_id, timestamp) for kind in self._asked)

    def _match(self, cam_id: int) -> list[PerceptionFrame]:
        """This camera's moments, oldest first, out while each is ready; one still waiting holds the newer ones until
        `KEPT` wait behind it."""
        frames: list[PerceptionFrame] = []
        moments: list[tuple[float, GpuImage]] = self._moments(cam_id)
        for index, (timestamp, image) in enumerate(moments):
            if not self._ready(cam_id, timestamp) and len(moments) - index < KEPT:
                break
            frames.append(self._frame(image, timestamp))
        return frames

    def _frame(self, image: GpuImage, timestamp: float) -> PerceptionFrame:
        """The frame of that moment, with the items of its own capture time that came."""
        cam_id: int = image.cam_id
        results: list[PerceptionResult] = []
        for kind, streams in self._results.items():
            found: tuple[PerceptionResult, float] | None = streams[cam_id].at(timestamp)
            if found is None:
                continue
            result, arrival = found
            results.append(result)
            setattr(self.settings, LATENCIES[kind], round((arrival - timestamp) * 1000.0, 2))
        self._last[cam_id] = timestamp
        # What came before this frame and was not taken never will be: a moment goes out in capture order
        self._images[cam_id].take_through(timestamp)
        for streams in self._results.values():
            streams[cam_id].take_through(timestamp)
        self._asks[cam_id].take_through(timestamp)
        return PerceptionFrame(image, results, timestamp)

    # ── Output ─────────────────────────────────────────────────────────

    def _emit(self, frames: list[PerceptionFrame]) -> None:
        """Frames to the callbacks, in order."""
        for frame in frames:
            self._callbacks(frame)
            now: float = time.perf_counter()
            self._rates[frame.cam_id].processed(now)
            self._latency_callbacks(self._latencies[frame.cam_id].add(now, frame.timestamp), now)
