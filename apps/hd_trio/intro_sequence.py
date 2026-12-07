"""Prerecorded pose sequence player for INTRO stages.

Loads an HDF5 recording via :class:`Player` and provides pose frames
through a lightweight :class:`SequenceDataProxy` that can be passed to
:class:`ViewWindow` in place of a full :class:`DataHub`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from modules.pose import BBox, Frame, FrameDict, ImagePoints2D, Player, Points2D
from modules.utils import Color

from .settings import IntroSequenceSettings

logger = logging.getLogger(__name__)


class SequenceDataProxy:
    """Minimal duck-typed stand-in for the blackboard.

    Only implements :meth:`get_frame`, which is the sole method
    :class:`ViewWindow` calls on its ``board`` reference.
    """

    def __init__(self) -> None:
        self._frames: FrameDict = {}

    def set_frames(self, frames: FrameDict) -> None:
        """Replace the stored frame dict."""
        self._frames = frames

    def clear(self) -> None:
        """Remove all stored frames."""
        self._frames = {}

    def get_frame(self, stage: int, track_id: int) -> Any | None:
        """Return the frame for *track_id*, ignoring *stage*."""
        return self._frames.get(track_id)


class FixedColorProxy:
    """Duck-typed stand-in for :class:`ColorSettings`.

    Returns the same color for every track, so the intro overlay
    renders with a single configurable color on all screens.
    """

    def __init__(self, settings: IntroSequenceSettings) -> None:
        self._settings = settings

    @property
    def track_colors(self) -> list[Color]:
        return [self._settings.color] * 16


class IntroSequencePlayer:
    """Plays a single recorded track across all cameras during INTRO.

    Wraps :class:`Player` to load HDF5 pose recordings and provides
    a per-frame ``update()`` that returns a :class:`FrameDict` with the
    selected ``source_track`` duplicated for each camera slot.

    The recording plays once from start to end.  After the last recorded
    frame the player deactivates and ``update()`` returns an empty dict.
    """

    def __init__(self, settings: IntroSequenceSettings, num_cams: int, data_path: str = "") -> None:
        self._settings = settings
        self._num_cams = num_cams
        self._data_path = data_path
        self._player = Player()
        self._active = False
        self._start_time = 0.0
        self._duration = 0.0
        self._time_offset = 0.0

        self._on_refresh_path()
        if settings.folder:
            self._load_folder(settings.folder)

        settings.bind(IntroSequenceSettings.folder, self._on_folder_changed)
        settings.bind(IntroSequenceSettings.refresh_path, self._on_refresh_path)
        settings.bind(IntroSequenceSettings.intro_path, self._on_refresh_path)

    def close(self) -> None:
        """Teardown: the settings bindings go."""
        self._settings.unbind(IntroSequenceSettings.folder, self._on_folder_changed)
        self._settings.unbind(IntroSequenceSettings.refresh_path, self._on_refresh_path)
        self._settings.unbind(IntroSequenceSettings.intro_path, self._on_refresh_path)

    def _base_path(self) -> Path:
        return Path(self._data_path) / self._settings.intro_path

    def _on_refresh_path(self, _=None) -> None:
        base = self._base_path()
        if not base.is_dir():
            self._settings.available_folders = []
            return
        folders = sorted(
            f.name for f in base.iterdir()
            if f.is_dir() and any(f.glob("pose_*.h5"))
        )
        self._settings.available_folders = folders

    def _on_folder_changed(self, folder: str) -> None:
        if folder:
            self._load_folder(folder)

    def _load_folder(self, folder: str) -> None:
        self.load(self._base_path() / folder)

    def load(self, folder: Path) -> None:
        """Load (or reload) a recording. Stops active playback first."""
        self.stop()
        self._player = Player()
        self._duration = 0.0
        self._time_offset = 0.0
        if folder.exists():
            self._player.load(folder)
            ts = self._player._all_timestamps
            if len(ts) > 0:
                self._time_offset = float(ts[0])
                self._duration = float(ts[-1]) - self._time_offset
                logger.info("IntroSequencePlayer loaded %.1fs from %s", self._duration, folder)
                self._adopt_source_track()
            else:
                logger.warning("no frames in %s", folder)
        else:
            logger.warning("folder not found: %s", folder)

    def _adopt_source_track(self) -> None:
        """Fall back to a track the recording actually holds.

        A recording made with `record_track` set to a side camera stores that
        track id, so the default `source_track` of 0 would find nothing and
        render no figure. An explicit choice is respected whenever that track
        is present, which keeps the older multi-track intro folders working.
        """
        tracks = sorted(self._player.get_frame_dict(self._time_offset).keys())
        if not tracks or self._settings.source_track in tracks:
            return
        logger.info("intro recording has no track %d, using track %d (available: %s)",
                    self._settings.source_track, tracks[0], tracks)
        self._settings.source_track = tracks[0]

    @property
    def active(self) -> bool:
        return self._active

    @property
    def duration(self) -> float:
        return self._duration

    def start(self, now: float) -> None:
        """Begin playback from the start of the recording at the tick's time `now`."""
        if self._duration <= 0.0:
            return
        self._active = True
        self._start_time = now
        if self._settings.verbose:
            logger.info("IntroSequencePlayer started")

    def stop(self) -> None:
        """Stop playback."""
        if self._active and self._settings.verbose:
            logger.info("IntroSequencePlayer stopped")
        self._active = False

    def update(self, now: float) -> FrameDict:
        """Return the frame dict at the tick's time `now`, mapped to all camera slots.

        Returns an empty dict when inactive or past the recording end.
        """
        if not self._active:
            if self._settings.loop and self._duration > 0.0:
                self._start_time = now
                self._active = True
            else:
                return {}

        elapsed = now - self._start_time
        if elapsed >= self._duration:
            if self._settings.loop:
                self._start_time += self._duration
                elapsed -= self._duration
            else:
                self._active = False
                if self._settings.verbose:
                    logger.info("IntroSequencePlayer finished (%.1fs)", elapsed)
                return {}

        query_ts = self._time_offset + elapsed
        source = self._player.get_frame_dict(query_ts)
        source_track = self._settings.source_track

        frame = source.get(source_track)
        if frame is None:
            return {}

        # A recording holds the points in their box; the view's window reads them in the image
        features = dict(frame._features)
        if ImagePoints2D not in frame:
            in_image: Points2D = frame[Points2D].to_image(frame[BBox].to_rect())
            features[ImagePoints2D] = ImagePoints2D(in_image.values, in_image.scores)

        # Duplicate the source track to each camera slot
        result: FrameDict = {}
        for cam_id in range(self._num_cams):
            result[cam_id] = Frame(cam_id, cam_id, frame.timestamp, dict(features))
        return result
