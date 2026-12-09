"""One chunk's play: a picture track's `StreamReader` for every camera's picture track the app needs and the chunk holds, from one moment to
another, the chunk's captures and the line tracks the app needs, and its clock (`PlayClock`). The player holds the
readers of the chunk playing, of the one loading, of the one ending while the next plays, and of those closing; a
chunk's readers load at once and start together.

The range is given in camera 0's frames (the timeline's) and found in every other camera by recorded time: each
camera plays its frames captured from half a frame period before camera 0's first frame to half a period after
its last; a range from a chunk's start or to its end takes every camera's from its start or to its end, where the
recorder cut them all at one time. A picture track is its own file; a clip without headers (version 1) holds a color
track, the app's first. A camera whose chunk is refused (`RefusedError`), or whose file cannot be read, plays nothing
of it."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from modules.video import Hardware, PixelFormat, StreamReader

from ..chunk import CaptureLine, Captures, ChunkFiles, LineTrack, RefusedError, held_headers, line_track_headers, \
    picture_headers, read_captures, read_line_track
from ..track import Picture, TrackHeader
from .play_clock import PlayClock
from .recording_folder import RecordingFolder

# (cam_id, track, picture, chunk_id, frame_id): a reader's picture, of the track it reads, as it decoded it
ChunkFrameCallback = Callable[[int, str, Picture, int, int], None]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Decoding:
    """How a player's readers decode a color track: to gray, to NV12 or to BGR; on which decoder; and at which rate
    for a clip without times."""
    gray: bool
    nv12: bool
    decoder: Hardware
    fps: float


def first_at(frames: Sequence[CaptureLine], timestamp: float) -> int:
    """The first frame captured at or after `timestamp`; `len(frames)` for none."""
    lo, hi = 0, len(frames)
    while lo < hi:
        mid: int = (lo + hi) // 2
        if frames[mid].timestamp < timestamp:
            lo = mid + 1
        else:
            hi = mid
    return lo


@dataclass(frozen=True)
class CameraChunk:
    """A camera's chunk as it is read before it plays: its files, its captures, the line tracks the app needs that it
    holds, the headers of every track it holds, by name, and each picture track's file."""
    files: ChunkFiles
    captures: Captures
    lines: dict[str, LineTrack]
    held: dict[str, TrackHeader]
    pictures: dict[str, Path]


def read_camera_chunk(files: ChunkFiles, needs: Sequence[TrackHeader]) -> CameraChunk:
    """A camera's chunk: a clip without headers holds the app's first color track. Raises a `RefusedError`, and
    OSError for a file that cannot be read."""
    captures: Captures = read_captures(files)
    held: dict[str, TrackHeader] = held_headers(captures.info)
    lines: dict[str, LineTrack] = {}
    for header in line_track_headers(needs):
        own: TrackHeader | None = held.get(header.name)
        track: LineTrack | None = read_line_track(files, own) if own is not None else None
        if track is not None:
            lines[header.name] = track
    pictures: dict[str, Path] = {header.name: files.picture(header.name) for header in picture_headers(list(held.values()))}
    if captures.info is None:
        color: TrackHeader | None = next((h for h in picture_headers(needs) if h.pixel_format == PixelFormat.COLOR), None)
        clip: Path | None = files.clip()
        if color is not None and clip is not None:
            held[color.name] = color
            pictures[color.name] = clip
    return CameraChunk(files, captures, lines, held, pictures)


class ChunkReaders:
    def __init__(self, folder: RecordingFolder, chunk: int, lo: int, hi: int | None, num_cams: int,
                 needs: list[TrackHeader], frame_callback: ChunkFrameCallback, decoding: Decoding,
                 known: 'ChunkReaders | None' = None) -> None:
        """The readers of `folder`'s `chunk`, camera 0's frames `lo` up to `hi` (None: to its end) and every other
        camera's of the same moments, of the picture tracks of `needs` each camera's chunk holds, each reader handing
        its pictures to `frame_callback` on its own thread. `known`: readers of the same chunk of the same folder,
        whose captures and lines are taken instead of read again (a loop over one chunk, a seek in it)."""
        self.folder: RecordingFolder = folder
        self.chunk: int = chunk
        self.needs: list[TrackHeader] = needs
        self._fps: float = decoding.fps
        self.tracks: dict[int, set[str]] = {}         # each camera's picture tracks: what its captures wait for
        self.cameras: dict[int, CameraChunk] = {}
        self.refused: dict[int, str] = {}             # the cameras whose chunk is refused or unreadable, and why
        if known is not None and known.folder.path == folder.path and known.chunk == chunk:
            self.cameras = dict(known.cameras)
            self.refused = dict(known.refused)
        else:
            for c in range(num_cams):
                files: ChunkFiles = folder.chunk_files(c, chunk)
                try:
                    camera: CameraChunk = read_camera_chunk(files, needs)
                    if not camera.pictures:
                        logger.warning('Camera %d has no chunk %d in %s', c, chunk, folder.name)
                        continue
                    self.cameras[c] = camera
                except (RefusedError, OSError) as e:
                    logger.error('Camera %d plays nothing of chunk %d of %s: %s', c, chunk, folder.name, e)
                    self.refused[c] = str(e)
        ranges: dict[int, tuple[int, int | None]] = {c: self._range(c, lo, hi) for c in range(num_cams)}
        self.first: dict[int, int] = {c: first for c, (first, _) in ranges.items()}    # each camera's first frame played
        timed: dict[int, Sequence[CaptureLine]] = {c: camera.captures.lines for c, camera in self.cameras.items()
                                                   if camera.captures.info is not None}
        self.clock: PlayClock = PlayClock(timed, self.first, decoding.fps)
        self.ready: bool = False                      # loaded, and a camera's first picture track plays (`make_ready`)
        self._readers: list[StreamReader] = []
        self._reader_tracks: dict[StreamReader, str] = {}   # each reader's picture track
        for c, camera in self.cameras.items():
            first, end = ranges[c]
            for header in picture_headers(needs):
                held: TrackHeader | None = camera.held.get(header.name)
                path: Path | None = camera.pictures.get(header.name)
                if held is None or not held.matches(header) or path is None or not path.is_file():
                    continue
                self._load(c, header, path, first, end, frame_callback, decoding)

    def _range(self, cam_id: int, lo: int, hi: int | None) -> tuple[int, int | None]:
        """Camera 0's frames `lo` to `hi` as this camera's, by recorded time; as they are without the times."""
        reference: CameraChunk | None = self.cameras.get(0)
        own: CameraChunk | None = self.cameras.get(cam_id)
        if cam_id == 0 or reference is None or own is None or reference.captures.info is None or own.captures.info is None \
                or not 0 <= lo < len(reference.captures.lines):
            return lo, hi
        frames: Sequence[CaptureLine] = reference.captures.lines
        fps: float = reference.captures.info.fps
        half: float = 0.5 / fps if fps > 0.0 else 0.0
        first: int = first_at(own.captures.lines, frames[lo].timestamp - half) if lo > 0 else 0
        if hi is None or not 0 < hi < len(frames):
            return first, None
        end: int = first_at(own.captures.lines, frames[hi - 1].timestamp + half)
        return first, max(end, first)

    def _load(self, cam_id: int, header: TrackHeader, path: Path, lo: int, hi: int | None,
              frame_callback: ChunkFrameCallback, decoding: Decoding) -> None:
        """A reader of the picture track `header`, its file at `path`."""
        pixel_format: PixelFormat = header.pixel_format if header.pixel_format is not None else PixelFormat.COLOR
        color: bool = pixel_format == PixelFormat.COLOR and not decoding.gray
        track, chunk = header.name, self.chunk
        reader = StreamReader(cam_id, lambda image, frame: frame_callback(cam_id, track, Picture(image, reader.nv12), chunk, frame),
                              color, decoding.decoder, decoding.fps, pixel_format=pixel_format, schedule=self.clock,
                              nv12=color and decoding.nv12)
        reader.load(str(path), lo, hi)
        self._readers.append(reader)
        self._reader_tracks[reader] = track
        self.tracks.setdefault(cam_id, set()).add(header.name)

    def capture_line(self, cam_id: int, frame_id: int) -> CaptureLine | None:
        """A camera's capture of the chunk; None for a clip without captures."""
        camera: CameraChunk | None = self.cameras.get(cam_id)
        if camera is None or not 0 <= frame_id < len(camera.captures.lines):
            return None
        return camera.captures.lines[frame_id]

    def lines(self, cam_id: int) -> dict[str, LineTrack]:
        """A camera's line tracks the app needs that its chunk holds."""
        camera: CameraChunk | None = self.cameras.get(cam_id)
        return camera.lines if camera is not None else {}

    def held(self, cam_id: int) -> dict[str, TrackHeader]:
        """The headers of every track a camera's chunk holds, by name."""
        camera: CameraChunk | None = self.cameras.get(cam_id)
        return camera.held if camera is not None else {}

    @property
    def period(self) -> float:
        """One frame period (s): at the recording's fps, at the decoding's for a clip without it."""
        return 1.0 / next((c.captures.info.fps for c in self.cameras.values()
                           if c.captures.info is not None and c.captures.info.fps > 0.0), self._fps)

    def loaded(self) -> bool:
        """Every reader's load has ended, loaded or failed."""
        return all(reader.is_loaded() or reader.has_failed() for reader in self._readers)

    def make_ready(self) -> bool:
        """Once loaded: a track whose load failed does not play, so no capture waits for it. Whether the chunk is
        ready to play: a camera plays the app's first picture track, without any it does not."""
        for reader in self._readers:
            track: str = self._reader_tracks[reader]
            if reader.has_failed() and track in self.tracks.get(reader.cam_id, ()):
                self.tracks[reader.cam_id].discard(track)
                logger.error('Camera %d plays no %s of chunk %d of %s: it did not load', reader.cam_id, track, self.chunk, self.folder.name)
        pictures: list[TrackHeader] = picture_headers(self.needs)
        self.ready = bool(pictures) and any(pictures[0].name in tracks for tracks in self.tracks.values())
        return self.ready

    def play(self) -> None:
        for reader in self._readers:
            if not reader.has_failed():
                reader.play()

    def wake(self) -> None:
        """Every reader's frame waiting for its moment looks at the clock again: a pause held it, or ended."""
        for reader in self._readers:
            reader.wake()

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
