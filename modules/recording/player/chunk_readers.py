"""One chunk's play: a reader for every camera's image track of the chunk, from one moment to another, its metadata and its
clock (`PlayClock`). The player holds the readers of the chunk playing, of the one loading, of the one ending while
the next plays, and of those closing; a chunk's readers load at once and start together.

The range is given in camera 0's frames (the timeline's) and found in every other camera by recorded time: each
camera plays its frames captured from half a frame period before camera 0's first frame to half a period after
its last; a range from a chunk's start or to its end takes every camera's from its start or to its end, where the
recorder cut them all at one time. A camera plays the tracks it
has (`Track`): color, depth where its chunk holds depth, and its confidence, decoded gray, where the chunk holds
that too (`ChunkInfo.confidence`). A camera whose chunk is refused (`RefusedError`), or whose file cannot be
read, plays nothing of it."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, cast

import numpy as np

from modules.video import DEPTH_STEP_MM, Hardware, StreamFrameCallback, StreamReader

from ..chunk import ChunkInfo, ChunkMetadata, Track, FrameMetadata, RefusedError, chunk_tracks, image_tracks, make_chunk_name, make_file_name, read_metadata
from .play_clock import PlayClock
from .recording_folder import RecordingFolder

# (cam_id, track, frame, chunk_id, frame_id): a reader's frame, of the track it reads
ChunkFrameCallback = Callable[[int, Track, np.ndarray, int, int], None]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Decoding:
    """How a player's readers decode: to gray, to NV12 or to BGR, on which decoder, at which rate for a clip
    without times, and the color-only clips' suffix."""
    gray: bool
    nv12: bool
    decoder: Hardware
    fps: float
    suffix: str


def first_at(frames: Sequence[FrameMetadata], timestamp: float) -> int:
    """The first frame captured at or after `timestamp`; `len(frames)` for none."""
    lo, hi = 0, len(frames)
    while lo < hi:
        mid: int = (lo + hi) // 2
        if frames[mid].timestamp < timestamp:
            lo = mid + 1
        else:
            hi = mid
    return lo


class ChunkReaders:
    def __init__(self, folder: RecordingFolder, chunk: int, lo: int, hi: int | None, num_cams: int, tracks: list[Track],
                 frame_callback: ChunkFrameCallback, decoding: Decoding, known: 'ChunkReaders | None' = None) -> None:
        """The readers of `folder`'s `chunk`, camera 0's frames `lo` up to `hi` (None: to its end) and every other
        camera's of the same moments, of the image `tracks` each camera has, each reader handing its frames to
        `frame_callback` on its own thread; a frame's tracklets, poses and players are None where `tracks` has not
        those tracks. `known`: readers of the same chunk of the same folder, whose metadata is taken instead of read again
        (a loop over one chunk, a seek in it)."""
        self.folder: RecordingFolder = folder
        self._unplayed: set[Track] = {Track.TRACKLETS, Track.POSES, Track.PLAYERS} - set(tracks)      # left out of a frame's metadata
        tracks = image_tracks(tracks)
        self._fps: float = decoding.fps
        self.chunk: int = chunk
        self.tracks: dict[int, set[Track]] = {}       # each camera's tracks: what its frames wait for
        self.metadata: dict[int, ChunkMetadata] = {}
        self._refused: set[int] = set()               # the cameras whose chunk is refused
        if known is not None and known.folder.path == folder.path and known.chunk == chunk:
            self.metadata = dict(known.metadata)
            self._refused = set(known._refused)
        else:
            for c in range(num_cams):
                try:
                    self._read_metadata(c, decoding.suffix)
                except (RefusedError, OSError) as e:
                    logger.error('Camera %d plays nothing of chunk %d of %s: %s', c, chunk, folder.name, e)
                    self._refused.add(c)
        ranges: dict[int, tuple[int, int | None]] = {c: self._range(c, lo, hi) for c in range(num_cams)}
        self.first: dict[int, int] = {c: first for c, (first, _) in ranges.items()}    # each camera's first frame played
        frames: dict[int, Sequence[FrameMetadata]] = {c: metadata.frames for c, metadata in self.metadata.items()}
        self.clock: PlayClock = PlayClock(frames, self.first, decoding.fps)
        self.ready: bool = False                      # loaded, and a camera's color plays (`make_ready`)
        self._readers: list[StreamReader] = []
        for c in range(num_cams):
            if c in self._refused:
                continue
            first, end = ranges[c]
            path = folder.path / make_chunk_name(c, chunk)
            if path.is_file():
                held: set[Track] = chunk_tracks(self.metadata[c].info if c in self.metadata else None)
                for track in tracks:
                    if track in held:
                        self._load(c, track, path, int(track), first, end, frame_callback, decoding, self.clock)
                continue
            for track in tracks:
                path = folder.path / make_file_name(c, track, chunk, decoding.suffix)
                if path.is_file():
                    self._load(c, track, path, 0, first, end, frame_callback, decoding, self.clock)
                elif track == Track.VIDEO:
                    logger.warning(f"File {path} not found")

    def _read_metadata(self, cam_id: int, suffix: str) -> None:
        """A camera's metadata of the chunk: attached to its `.mkv`, or beside its `.mp4`; an old clip has none."""
        path: Path = self.folder.path / make_chunk_name(cam_id, self.chunk)
        if path.is_file():
            self.metadata[cam_id] = read_metadata(path, cam_id)
            return
        clip: Path = self.folder.path / make_file_name(cam_id, Track.VIDEO, self.chunk, suffix)
        beside: ChunkMetadata = read_metadata(clip, cam_id) if clip.is_file() else ChunkMetadata(None, [])
        if beside.info is not None:
            self.metadata[cam_id] = beside

    def _range(self, cam_id: int, lo: int, hi: int | None) -> tuple[int, int | None]:
        """Camera 0's frames `lo` to `hi` as this camera's, by recorded time; as they are without the times."""
        reference: ChunkMetadata | None = self.metadata.get(0)
        own: ChunkMetadata | None = self.metadata.get(cam_id)
        if cam_id == 0 or reference is None or own is None or not 0 <= lo < len(reference.frames):
            return lo, hi
        half: float = 0.5 / reference.info.fps if reference.info is not None and reference.info.fps > 0.0 else 0.0
        first: int = first_at(own.frames, reference.frames[lo].timestamp - half) if lo > 0 else 0
        if hi is None or not 0 < hi < len(reference.frames):
            return first, None
        end: int = first_at(own.frames, reference.frames[hi - 1].timestamp + half)
        return first, max(end, first)

    def _load(self, cam_id: int, track: Track, path: Path, index: int, lo: int, hi: int | None,
              frame_callback: ChunkFrameCallback, decoding: Decoding, clock: PlayClock | None) -> None:
        """A reader of `track`, the file's stream `index`: the color as decoded, the depth as millimeters, its unit the
        chunk's, the confidence gray."""
        info: ChunkInfo | None = self.info(cam_id)
        color: bool = track == Track.VIDEO and not decoding.gray
        reader = StreamReader(cam_id, track, cast(StreamFrameCallback, frame_callback), color, decoding.decoder,
                              decoding.fps, index, track == Track.DEPTH, clock,
                              color and decoding.nv12, info.depth_step_mm if info is not None else DEPTH_STEP_MM)
        reader.load(str(path), self.chunk, lo, hi)
        self._readers.append(reader)
        self.tracks.setdefault(cam_id, set()).add(track)

    def info(self, cam_id: int) -> ChunkInfo | None:
        """The chunk's fixed info for a camera; None for a recording without it."""
        metadata: ChunkMetadata | None = self.metadata.get(cam_id)
        return metadata.info if metadata is not None else None

    @property
    def period(self) -> float:
        """One frame period (s): at the recording's fps, at the decoding's for a clip without it."""
        return 1.0 / next((m.info.fps for m in self.metadata.values() if m.info is not None and m.info.fps > 0.0), self._fps)

    def frame(self, cam_id: int, frame_id: int) -> FrameMetadata | None:
        """What the chunk keeps of a camera's frame; None for a recording without it."""
        metadata: ChunkMetadata | None = self.metadata.get(cam_id)
        if metadata is None or not 0 <= frame_id < len(metadata.frames):
            return None
        frame: FrameMetadata = metadata.frames[frame_id]
        if not self._unplayed:
            return frame
        return replace(frame, tracklets=None if Track.TRACKLETS in self._unplayed else frame.tracklets,
                       poses=None if Track.POSES in self._unplayed else frame.poses,
                       players=None if Track.PLAYERS in self._unplayed else frame.players)

    def loaded(self) -> bool:
        """Every reader's load has ended, loaded or failed."""
        return all(reader.is_loaded() or reader.has_failed() for reader in self._readers)

    def make_ready(self) -> bool:
        """Once loaded: a track whose load failed does not play, so no frame waits for it. Whether the chunk is ready
        to play: a camera's color plays, without any it does not."""
        for reader in self._readers:
            track: Track = cast(Track, reader.frame_type)
            if reader.has_failed() and track in self.tracks.get(reader.cam_id, ()):
                self.tracks[reader.cam_id].discard(track)
                logger.error('Camera %d plays no %s of chunk %d of %s: it did not load', reader.cam_id, track.name, self.chunk, self.folder.name)
        self.ready = any(Track.VIDEO in tracks for tracks in self.tracks.values())
        return self.ready

    def play(self) -> None:
        for reader in self._readers:
            if not reader.has_failed():
                reader.play()

    def finished(self) -> bool:
        """No reader plays any more."""
        return not any(reader.is_playing() for reader in self._readers)

    def stop(self) -> None:
        for reader in self._readers:
            reader.stop()

    def stopped(self) -> bool:
        return all(reader.is_stopped() for reader in self._readers)

    def join(self) -> None:
        for reader in self._readers:
            reader.join()
