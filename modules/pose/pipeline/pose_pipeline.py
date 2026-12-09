"""PosePipeline — an app's pose pipeline, built once from its ``PipelineSpec``.

The builder resolves the spec at startup into direct callback chains, the same as hand wiring; nothing
walks the graph per frame. A stage runs its steps in order: the per-pose steps that follow each other in
one ``FilterTracker`` sized from the ids that reach the stage, a group step on the whole frame between
them (stamping the poses, writing the group record). The stage's steps are timed as ``Pose <stage>``; the
crossing's ``InterpolatorTracker`` as ``Pose interpolate``.

The frame domain is one stage of the data pipeline (``utils.Stage``): a frame source's push (the poses of one capture
time) is queued for its own thread, which runs the source's stage and the frame-domain stages that read it. Its slot
holds one push: a newer one drops the waiting one, counted as one whose steps failed, and the dropped push goes on in its place:
its players' poses with NaN points and score 0.0 run through the steps like any push and out through the
same callbacks, in order. A moment dropped before the pipeline comes as such a push already. A push before ``start``
is an error, one after ``stop`` is let go.

The group record travels with the poses: a source's stage starts a fresh one on every push, a stage that reads
another gets that stage's record, and the latest record is held across the crossing, where the tick re-stamps it. Frames leave a stage in one order: the app's callbacks (board, recorders, OSC),
the record's, then the stage's window tracker, then the stages that read it. ``update(domain, now)`` drives the
stages a tick enters: the interpolators of the crossing, then the tick sources polled at ``now``, their poses
merged, and the stage's steps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable

from modules.utils import FPS, Broadcast, Latency, PerformanceTimer, Stage

from ..features import Points2D
from ..frame import Frame, FrameDict, FrameDictCallback, GroupRecord, GroupCallback, has_points, replace, replace_group
from ..nodes import GroupNode
from ..trackers import FilterPipeline, FilterTracker, InterpolatorPipeline, InterpolatorTracker
from ..window import WindowTracker
from .settings import PosePipelineSettings
from .spec import Domain, FrameSource, GroupStep, Merge, PipelineSpec, PoseStep, StageSpec, TickSource

logger = logging.getLogger(__name__)

StageFunction = Callable[[FrameDict, GroupRecord], tuple[FrameDict, GroupRecord]]
StageCallback = Callable[[FrameDict, GroupRecord], None]


def _stage_name(stage: int) -> str:
    return getattr(stage, 'name', str(stage)).lower()


def _stamp(frames: FrameDict, fallback: float) -> float:
    """The newest stamp of the frames, or ``fallback`` when there are none."""
    return max((frame.timestamp for frame in frames.values()), default=fallback)


@dataclass
class _Stage:
    """One built stage: what reaches it, what it emits to, and what the tick drives."""
    spec:          StageSpec
    track_ids:     list[int]
    outputs:       Broadcast[[FrameDict]]                             # the app's frames callbacks
    group_outputs: Broadcast[[GroupRecord]]                           # the app's group callbacks
    latency:       Latency                                            # a frame stage's, from the poses' capture
    readers:       list[StageCallback] = field(default_factory=list)  # the stages that read this one
    window:        WindowTracker | None = None
    latency_outputs: Broadcast[[float, float]] = field(default_factory=lambda: Broadcast(name='pose stage latency'))
    entry:         StageCallback | None = None                        # the stage's steps, then its emit
    interpolators: InterpolatorTracker | None = None                  # the crossing, when the tick enters here
    sources:       list[TickSource] = field(default_factory=list)     # polled on the tick
    held_group:    GroupRecord = field(default_factory=GroupRecord)   # the latest record from across the crossing

    @property
    def name(self) -> str:
        return _stage_name(self.spec.stage)


class PosePipeline:
    """The pipeline built from a ``PipelineSpec``; see the module docstring."""

    def __init__(self, settings: PosePipelineSettings, spec: PipelineSpec) -> None:
        self.settings: PosePipelineSettings = settings
        self._rate: FPS = FPS()             # the sets the frame stages have handed on
        self._pose_rate: FPS = FPS()        # those with points
        self._stages: dict[int, _Stage] = {}
        self._ticked: dict[Domain, list[_Stage]] = {}
        self._trackers: dict[int, list[FilterTracker]] = {}      # the per-pose steps of each stage, for reset()
        self._threads: list[Stage[FrameDict]] = []               # each frame source's stage thread
        for stage_spec in spec.stages:
            self._build(stage_spec)

    # -- The app's side -------------------------------------------------------------

    def start(self) -> None:
        """The frame domain's thread, before its source pushes."""
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        for thread in self._threads:
            thread.stop()
        for stage in self._stages.values():
            if stage.window is not None:
                stage.window.close()

    def settle(self, timeout: float = 2.0) -> bool:
        """Waits until every push so far has run through the frame domain; False when `timeout` (s) ran out."""
        return all(thread.settle(timeout) for thread in self._threads)

    @property
    def stages(self) -> list[int]:
        return list(self._stages)

    def track_ids(self, stage: int) -> list[int]:
        """The ids that reach ``stage``."""
        return list(self._stage(stage).track_ids)

    def add_frames_callback(self, stage: int, callback: FrameDictCallback) -> None:
        """Subscribe to a stage's poses; the callbacks run before the stage's window tracker and readers."""
        self._stage(stage).outputs.add_callback(callback)

    def add_group_callback(self, stage: int, callback: GroupCallback) -> None:
        """Subscribe to a stage's group record; the callbacks run right after the frames callbacks."""
        self._stage(stage).group_outputs.add_callback(callback)

    def add_latency_callback(self, stage: int, callback: Callable[[float, float], None]) -> None:
        """Subscribe to a frame-domain stage's latency: each set's, from its newest pose's capture (ms), and when it
        came out (perf_counter); a set without poses has none."""
        self._stage(stage).latency_outputs.add_callback(callback)

    def window(self, stage: int) -> WindowTracker:
        """The stage's window tracker (a stage with window settings)."""
        window = self._stage(stage).window
        if window is None:
            raise ValueError(f"pose stage {_stage_name(stage)} has no window settings")
        return window

    def update(self, domain: Domain, now: float) -> None:
        """One tick of an output domain at ``now`` (perf_counter): the stages the tick enters, in order, and the
        monitors."""
        self._write_rates(now)
        for stage in self._ticked.get(domain, ()):
            frames: FrameDict = stage.interpolators.update(now) if stage.interpolators is not None else {}
            if stage.sources:
                frames = self._merge(frames, stage.sources, now)
            assert stage.entry is not None
            stage.entry(frames, replace_group(stage.held_group, {}, timestamp=now))

    def pose_at(self, stage: int, track_id: int, time: float) -> Frame | None:
        """``track_id``'s pose as the crossing into ``stage`` reads it at ``time`` (perf_counter), without advancing
        it: the interpolators' pose, before the stage's steps; None without one."""
        interpolators: InterpolatorTracker | None = self._stage(stage).interpolators
        if interpolators is None:
            raise ValueError(f"pose stage {_stage_name(stage)} is not a crossing")
        return interpolators.pose_at(track_id, time)

    def _write_rates(self, now: float) -> None:
        s = self.settings
        s.avg_fps = round(self._rate.get_rate_average(now))
        s.pose_fps = round(self._pose_rate.get_rate_average(now))
        last: _Stage | None = next((stage for stage in reversed(self._stages.values()) if stage.spec.domain == Domain.FRAME), None)
        if last is not None:
            s.latency = round(last.latency.get_average(now), 0)

    def _count(self, frames: FrameDict) -> None:
        """A set has run through the frame stages."""
        now: float = perf_counter()
        self._rate.processed(now)
        if any(has_points(frame) for frame in frames.values()):
            self._pose_rate.processed(now)

    def reset(self) -> None:
        """Reset every stage's steps, crossing, held record and window."""
        for stage in self._stages.values():
            if stage.interpolators is not None:
                stage.interpolators.reset()
            if stage.window is not None:
                stage.window.reset()
            stage.held_group = GroupRecord()
            for step in stage.spec.steps:
                if isinstance(step, GroupStep):
                    step.node.reset()
            for tracker in self._trackers.get(stage.spec.stage, ()):
                tracker.reset()

    # -- The build --------------------------------------------------------------------

    def _stage(self, stage: int) -> _Stage:
        try:
            return self._stages[stage]
        except KeyError:
            raise ValueError(f"pose stage {_stage_name(stage)} is not in the pipeline") from None

    @staticmethod
    def _merge(frames: FrameDict, sources: list[TickSource], now: float) -> FrameDict:
        polled = [(source, source.update(now)) for source in sources]
        solo = [polled_frames for source, polled_frames in polled if source.solo]
        if solo:
            merged: FrameDict = {}
            for polled_frames in solo:
                merged.update(polled_frames)
            return merged
        merged = dict(frames)
        for _, polled_frames in polled:
            merged.update(polled_frames)
        return merged

    def _build(self, spec: StageSpec) -> None:
        name = _stage_name(spec.stage)
        if spec.stage in self._stages:
            raise ValueError(f"pose stage {name} is declared twice")
        input_stage, frame_source, sources = self._inputs(spec)

        # The ids that reach the stage: the union of its inputs', which must not overlap.
        track_ids: list[int] = []
        if input_stage is not None:
            track_ids.extend(input_stage.track_ids)
        if frame_source is not None:
            track_ids.extend(frame_source.track_ids)
        for source in sources:
            overlap = set(track_ids).intersection(source.track_ids)
            if overlap:
                raise ValueError(f"pose stage {name}: the ids {sorted(overlap)} reach it from two inputs")
            track_ids.extend(source.track_ids)
        if not track_ids:
            raise ValueError(f"pose stage {name} has no ids reaching it")

        stage = _Stage(spec, track_ids, Broadcast(name=f'pose stage {name} frames'),
                       Broadcast(name=f'pose stage {name} group'), Latency(f'Pose {name} latency'), sources=sources)
        if spec.window is not None:
            stage.window = WindowTracker(track_ids, spec.window, features=spec.window_features)

        crossing = input_stage is not None and input_stage.spec.domain != spec.domain
        if crossing:
            assert input_stage is not None
            stage.interpolators = InterpolatorTracker({
                tid: InterpolatorPipeline([step.build() for step in spec.interpolators]) for tid in input_stage.track_ids
            }, name="Pose interpolate")

            def cross(frames: FrameDict, group: GroupRecord, stage: _Stage = stage) -> None:
                assert stage.interpolators is not None
                stage.interpolators.set(frames)
                stage.held_group = group
            input_stage.readers.append(cross)

        stage.entry = self._chain(stage, track_ids)

        if frame_source is not None:
            def run(frames: FrameDict, stage: _Stage = stage) -> None:
                assert stage.entry is not None
                stage.entry(frames, GroupRecord(timestamp=_stamp(frames, 0.0)))
                self._count(frames)

            def dropped(frames: FrameDict) -> None:
                run({track_id: replace(frame, {Points2D: Points2D.create_dummy()}) for track_id, frame in frames.items()})
            thread: Stage[FrameDict] = Stage(f'PosePipeline {name}', job=run, drop=dropped, size=1)
            self._threads.append(thread)
            frame_source.add_frames_callback(thread.submit)
        elif input_stage is not None and not crossing:
            input_stage.readers.append(stage.entry)
        if crossing or sources:
            self._ticked.setdefault(spec.domain, []).append(stage)
        self._stages[spec.stage] = stage

    def _inputs(self, spec: StageSpec) -> tuple[_Stage | None, FrameSource | None, list[TickSource]]:
        """The stage's declared inputs, checked against its domain."""
        name = _stage_name(spec.stage)
        inputs = list(spec.input.inputs) if isinstance(spec.input, Merge) else [spec.input]
        if isinstance(spec.input, Merge) and spec.domain == Domain.FRAME:
            raise ValueError(f"pose stage {name}: the frame domain takes one push source, not a merge")
        input_stage: _Stage | None = None
        frame_source: FrameSource | None = None
        sources: list[TickSource] = []
        for item in inputs:
            if isinstance(item, int):
                if item not in self._stages:
                    raise ValueError(f"pose stage {name} reads stage {_stage_name(item)}, which is not declared before it")
                if input_stage is not None:
                    raise ValueError(f"pose stage {name} reads two stages; a stage reads one")
                input_stage = self._stages[item]
            elif isinstance(item, TickSource):
                if spec.domain == Domain.FRAME:
                    raise ValueError(f"pose stage {name}: a tick source joins in an output domain, not the frame domain")
                sources.append(item)
            elif isinstance(item, FrameSource):
                if spec.domain != Domain.FRAME or len(inputs) > 1:
                    raise ValueError(f"pose stage {name}: a frame source is the one input of a frame-domain stage")
                frame_source = item
            else:
                raise ValueError(f"pose stage {name}: {item!r} is not a stage, a source or a merge")

        crossing = input_stage is not None and input_stage.spec.domain != spec.domain
        if crossing:
            assert input_stage is not None
            if input_stage.spec.domain != Domain.FRAME or spec.domain == Domain.FRAME:
                raise ValueError(f"pose stage {name} crosses from {input_stage.spec.domain.name} to {spec.domain.name}; "
                                 "the interpolators cross from the frame domain to an output domain only")
            if not spec.interpolators:
                raise ValueError(f"pose stage {name} crosses into {spec.domain.name} without interpolators")
        elif spec.interpolators:
            raise ValueError(f"pose stage {name} declares interpolators but does not cross a domain")
        if sources and input_stage is not None and not crossing:
            raise ValueError(f"pose stage {name}: a tick source joins at the stage the tick drives, "
                             "the crossing or a stage of sources only")
        return input_stage, frame_source, sources

    def _chain(self, stage: _Stage, track_ids: list[int]) -> StageCallback:
        """The stage's steps as one callable; the tail emits the stage's frames and record."""
        timer = PerformanceTimer(name=f"Pose {stage.name}", sample_count=200)

        functions: list[StageFunction] = []
        run: list[PoseStep] = []

        def close_run() -> None:
            if run:
                tracker = FilterTracker({tid: FilterPipeline([step.build() for step in run]) for tid in track_ids})
                self._trackers.setdefault(stage.spec.stage, []).append(tracker)
                functions.append(_per_pose(tracker))
                run.clear()

        for step in stage.spec.steps:
            if isinstance(step, PoseStep):
                run.append(step)
            elif isinstance(step, GroupStep):
                close_run()
                functions.append(_group(step.node))
            else:
                raise ValueError(f"pose stage {stage.name}: {step!r} is not a step")
        close_run()

        def emit(frames: FrameDict, group: GroupRecord) -> None:
            if stage.spec.domain == Domain.FRAME and frames:        # an output stage's frames carry the tick
                now: float = perf_counter()
                stage.latency_outputs(stage.latency.add(now, _stamp(frames, now)), now)
            stage.outputs(frames)
            stage.group_outputs(group)
            if stage.window is not None:
                try:
                    stage.window.process(frames)
                except Exception:       # caught: the stage's frames are handed on already
                    logger.exception("Error in the window of pose stage %s", stage.name)
            for reader in stage.readers:
                try:
                    reader(frames, group)
                except Exception:
                    logger.exception("Error in a stage reading pose stage %s", stage.name)

        if not functions:
            return emit

        def run_stage(frames: FrameDict, group: GroupRecord) -> None:
            start = perf_counter()
            for function in functions:
                frames, group = function(frames, group)
            timer.add_time((perf_counter() - start) * 1000.0, report=False)
            emit(frames, group)
        return run_stage


def _per_pose(tracker: FilterTracker) -> StageFunction:
    def run(frames: FrameDict, group: GroupRecord) -> tuple[FrameDict, GroupRecord]:
        return tracker.process(frames), group
    return run


def _group(node: GroupNode) -> StageFunction:
    """The poses stamped first, so the record is written from the poses as the step left them."""
    def run(frames: FrameDict, group: GroupRecord) -> tuple[FrameDict, GroupRecord]:
        frames = node.process(frames)
        return frames, node.record(frames, group)
    return run
