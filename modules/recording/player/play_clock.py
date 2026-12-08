"""The recorded time of a play: when the player hands each recorded frame over, on `perf_counter`."""

from collections.abc import Mapping, Sequence
from threading import Lock

from ..chunk import CaptureLine


class _Origin:
    """A play's origin on `perf_counter`, shared by the clocks of the chunks that run on from each other, so a
    catch-up by one reader moves them all."""

    def __init__(self, origin: float) -> None:
        self.lock: Lock = Lock()
        self.origin: float = origin
        self.held_at: float | None = None       # when a pause held it; None while it runs
        self.until: float | None = None         # while held: the frames captured up to it (recorded time) are due


class PlayClock:
    """The recorded time of one chunk's play, on `perf_counter`: the `FrameSchedule` every reader of the chunk
    shares. From `start` frame `n` of a camera is captured at the origin plus its recorded capture time minus the
    base, the earliest first frame's of the cameras (`capture`), and due then (`moment`); a frame lost live leaves its gap. A reader that falls behind moves the origin for every reader, as
    far as its frame is still behind (`catch_up`).
    The chunk after it in the recording carries its origin and base on (`carry_on`): the two clocks share the
    origin, so the recorded time runs on across the two while both play. The play after a loop starts one frame period
    after the last frame of the play before it (`loop_on`). A camera without recorded times (an old
    clip) is paced on the same origin at `fps`: frame `n` captured, and due, at the origin plus `n` from its first
    over `fps`, so the cameras of such a recording come as a synced rig's do. A pause holds the origin (`hold`), a
    step lets the frames up to a capture out at once and holds again (`step`), and the pause's end moves the origin on
    by the paused time (`release`)."""

    def __init__(self, frames: Mapping[int, Sequence[CaptureLine]], firsts: dict[int, int], fps: float = 0.0) -> None:
        """`frames`: each camera's capture lines by frame number; `firsts`: each camera's frame number the play starts
        at; `fps`: the pace of a camera without recorded times, 0 for none."""
        self._frames: Mapping[int, Sequence[CaptureLine]] = frames
        self._firsts: dict[int, int] = firsts
        self._fps: float = fps
        starts: list[float] = [cam_frames[firsts.get(c, 0)].timestamp for c, cam_frames in frames.items()
                               if 0 <= firsts.get(c, 0) < len(cam_frames)]
        self._base: float | None = min(starts) if starts else None
        self._origin: _Origin | None = None
        self._last: float | None = None     # the latest capture of the frames come up, from the origin, under its lock
        self._read: dict[tuple[int, int], float] = {}   # the origin each frame's moment was last read on, under its lock

    @property
    def has_times(self) -> bool:
        """Whether the chunk has recorded times: only then can the chunk after it run on from them."""
        return self._base is not None

    def start(self, origin: float) -> None:
        self._origin = _Origin(origin)

    def carry_on(self, before: 'PlayClock', now: float) -> None:
        """Run on from `before`, the clock of the chunk played before this one in the recording: its origin, shared,
        and its base, when it has both and this chunk has times; else a new start at `now`."""
        if before._origin is None or before._base is None or self._base is None:
            self.start(now)
            return
        self._origin, self._base = before._origin, before._base

    def loop_on(self, before: 'PlayClock', period: float, now: float) -> None:
        """Start one frame `period` after the last frame of `before`, the clock of the play that ended at the loop; at
        `now` when it had none."""
        origin: _Origin | None = before._origin
        if origin is None:
            self.start(now)
            return
        with origin.lock:
            start: float = origin.origin + before._last + period if before._last is not None else now
        self.start(start)

    def hold(self, now: float) -> None:
        """A pause at `now`: no frame is due until `release`. The chunks that run on from each other are held together."""
        origin: _Origin | None = self._origin
        if origin is None:
            return
        with origin.lock:
            if origin.held_at is None:
                origin.held_at = now
                origin.until = None

    def step(self, timestamp: float, tolerance: float, now: float) -> None:
        """Held, at `now`: the frames captured up to `timestamp` plus `tolerance` (recorded time) are due, the one
        captured at `timestamp` now, and the clock stays held after them."""
        origin: _Origin | None = self._origin
        if origin is None or self._base is None:
            return
        with origin.lock:
            origin.origin = now - (timestamp - self._base)
            origin.held_at = now
            origin.until = timestamp + tolerance

    def release(self, now: float) -> None:
        """The pause ends at `now`: the origin moves on by the paused time, so the held frame comes next."""
        origin: _Origin | None = self._origin
        if origin is None:
            return
        with origin.lock:
            if origin.held_at is not None:
                origin.origin += now - origin.held_at
                origin.held_at = None
                origin.until = None

    def paused(self) -> bool:
        origin: _Origin | None = self._origin
        if origin is None:
            return False
        with origin.lock:
            return origin.held_at is not None

    def held(self, cam_id: int, frame_id: int) -> bool:
        """The clock is paused short of the frame: it waits for the pause's end or a step to it."""
        origin: _Origin | None = self._origin
        if origin is None:
            return False
        with origin.lock:
            if origin.held_at is None:
                return False
            if origin.until is None:
                return True
            frame: CaptureLine | None = self._frame(cam_id, frame_id)
            return frame is None or frame.timestamp > origin.until

    def catch_up(self, cam_id: int, frame_id: int, now: float) -> float:
        """The frame found overdue at `now`: the origin moves as far as the frame is still behind, and its moment
        after it."""
        origin: _Origin | None = self._origin
        if origin is None:
            return now
        with origin.lock:
            due: float | None = self._capture(cam_id, frame_id, origin.origin)
            if due is None:
                return now
            late: float = now - due
            if late > 0.0:
                origin.origin += late
            self._read[(cam_id, frame_id)] = origin.origin
            return due + max(late, 0.0)

    def capture(self, cam_id: int, frame_id: int) -> float | None:
        """When the frame was captured, on the play's clock: on the origin its moment was last read on, so the stamp
        and the hand-over agree when a catch-up moved the origin while the frame waited."""
        origin: _Origin | None = self._origin
        if origin is None:
            return None
        with origin.lock:
            read: float | None = self._read.pop((cam_id, frame_id), None)
            for key in [k for k in self._read if k[0] == cam_id and k[1] < frame_id]:
                del self._read[key]         # frames of this camera that never went out
            return self._capture(cam_id, frame_id, read if read is not None else origin.origin)

    def moment(self, cam_id: int, frame_id: int) -> float | None:
        """When the frame is handed over: at its capture."""
        origin: _Origin | None = self._origin
        if origin is None:
            return None
        with origin.lock:
            self._read[(cam_id, frame_id)] = origin.origin
            capture: float | None = self._capture(cam_id, frame_id, origin.origin)
            if capture is not None:
                self._last = max(capture - origin.origin, self._last if self._last is not None else 0.0)
            return capture

    def _capture(self, cam_id: int, frame_id: int, origin: float) -> float | None:
        if cam_id not in self._frames:
            return origin + (frame_id - self._firsts.get(cam_id, 0)) / self._fps if self._fps > 0.0 else None
        frame: CaptureLine | None = self._frame(cam_id, frame_id)
        if frame is None or self._base is None:
            return None
        return origin + frame.timestamp - self._base

    def _frame(self, cam_id: int, frame_id: int) -> CaptureLine | None:
        cam_frames: Sequence[CaptureLine] | None = self._frames.get(cam_id)
        if cam_frames is None or not 0 <= frame_id < len(cam_frames):
            return None
        return cam_frames[frame_id]
