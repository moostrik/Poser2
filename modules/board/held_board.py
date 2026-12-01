from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, TYPE_CHECKING

from .camera_tracklets import HasCameraTracklets
from .frames import HasFrames
from .perception_frames import HasPerceptionFrames
from .time_series import HasTimeSeries
from .tracklets import HasTracklets
from .windows import HasWindows, WindowSource

if TYPE_CHECKING:
    import numpy as np
    from modules.camera import CameraTracklet, CameraTracklets
    from modules.perception import PerceptionFrame
    from modules.pose import BaseFeature, FeatureWindow, Frame
    from modules.tracker import Tracklet


class HoldableBoard(HasFrames, HasWindows, HasCameraTracklets, HasTracklets[None], HasTimeSeries, HasPerceptionFrames, Protocol):
    """The slices of a board that `HeldBoard` holds."""


@dataclass(frozen=True)
class _Reads:
    """What the board held at the moment it was held."""
    frames: dict[int, dict[int, Frame]]
    windows: dict[tuple[int, int, type[BaseFeature]], FeatureWindow]
    camera_tracklets: dict[int, list[CameraTracklet] | None]
    tracklets: dict[int, Tracklet[None]]
    time_end: float
    time_series: dict[IntEnum, tuple[np.ndarray, np.ndarray]]


class HeldBoard:
    """A board as the render reads it: `board`'s own values, or, while held, all the values there were when the hold
    began, whichever the reader asks for. Writes go to `board`, held or not; perception frames that come in during a
    hold are dropped. Read and held on the render's thread."""

    def __init__(self, board: HoldableBoard, stages: Iterable[int], features: Iterable[type[BaseFeature]], num_cams: int) -> None:
        """`stages`, `features` and `num_cams` are what a reader can ask for."""
        self._board: HoldableBoard = board
        self._stages: list[int] = list(stages)
        self._features: list[type[BaseFeature]] = list(features)
        self._num_cams: int = num_cams
        self._reads: _Reads | None = None

    def set_held(self, held: bool) -> None:
        """Hold the board's values of this moment, or let go of them."""
        if held == (self._reads is not None):
            return
        self._reads = self._read_all() if held else None

    def _read_all(self) -> _Reads:
        board: HoldableBoard = self._board
        frames: dict[int, dict[int, Frame]] = {stage: board.get_frames(stage) for stage in self._stages}
        windows: dict[tuple[int, int, type[BaseFeature]], FeatureWindow] = {}
        for stage, poses in frames.items():
            for track_id in poses:
                for feature in self._features:
                    window: FeatureWindow | None = board.get_window(stage, track_id, feature)
                    if window is not None:
                        windows[(stage, track_id, feature)] = window
        end, series = board.get_time_series(math.inf)
        return _Reads(frames, windows, {i: board.get_camera_tracklets(i) for i in range(self._num_cams)},
                      board.get_tracklets(), end, series)

    # ========== Reads ==========

    def get_frame(self, stage: int, track_id: int) -> Frame | None:
        reads: _Reads | None = self._reads
        return reads.frames.get(stage, {}).get(track_id) if reads is not None else self._board.get_frame(stage, track_id)

    def get_frames(self, stage: int) -> dict[int, Frame]:
        reads: _Reads | None = self._reads
        return reads.frames.get(stage, {}) if reads is not None else self._board.get_frames(stage)

    def get_window(self, stage: int, track_id: int, feature_type: type[BaseFeature]) -> FeatureWindow | None:
        reads: _Reads | None = self._reads
        if reads is not None:
            return reads.windows.get((stage, track_id, feature_type))
        return self._board.get_window(stage, track_id, feature_type)

    def get_camera_tracklets(self, cam_id: int) -> list[CameraTracklet] | None:
        reads: _Reads | None = self._reads
        return reads.camera_tracklets.get(cam_id) if reads is not None else self._board.get_camera_tracklets(cam_id)

    def get_tracklets(self) -> dict[int, Tracklet[None]]:
        reads: _Reads | None = self._reads
        return reads.tracklets if reads is not None else self._board.get_tracklets()

    def get_time_series(self, window: float) -> tuple[float, dict[IntEnum, tuple[np.ndarray, np.ndarray]]]:
        reads: _Reads | None = self._reads
        if reads is None:
            return self._board.get_time_series(window)
        start: float = reads.time_end - window
        return reads.time_end, {series: (timestamps[timestamps >= start], values[timestamps >= start])
                                for series, (timestamps, values) in reads.time_series.items()}

    def take_perception_frames(self, cam_id: int) -> list[PerceptionFrame]:
        """The camera's frames since the last take; none while held, and those waiting are dropped."""
        frames: list[PerceptionFrame] = self._board.take_perception_frames(cam_id)
        return [] if self._reads is not None else frames

    # ========== Writes ==========

    def set_frames(self, stage: int, frames: dict[int, Frame]) -> None:
        self._board.set_frames(stage, frames)

    def set_window_source(self, stage: int, source: WindowSource) -> None:
        self._board.set_window_source(stage, source)

    def set_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        self._board.set_camera_tracklets(cam_tracklets)

    def set_tracklets(self, tracklets: dict[int, Tracklet[None]]) -> None:
        self._board.set_tracklets(tracklets)

    def set_time_sample(self, series: IntEnum, value: float, timestamp: float) -> None:
        self._board.set_time_sample(series, value, timestamp)

    def set_perception_frame(self, frame: PerceptionFrame) -> None:
        self._board.set_perception_frame(frame)
