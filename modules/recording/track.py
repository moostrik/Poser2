"""A track of a recording and the protocol of the producer that makes it: what the track is (`TrackHeader`), an item on
its way to the recorder (`Sample`), and the producer's round trip of its items into its tracks' pictures and lines and
back (`TrackCodec`)."""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from modules.video import Fidelity, PixelFormat

if TYPE_CHECKING:
    from .capture import Capture


class TrackKind(IntEnum):
    """A track of pictures, a stream of the chunk, or of lines, a jsonl of its own."""
    PICTURE = 0
    LINE = 1


class CaptureRole(IntEnum):
    """How a capture takes a track: its item completes the capture, or follows it, a later one ending the wait."""
    COMPLETES = 0
    FOLLOWS = 1


@dataclass(frozen=True)
class TrackHeader:
    """One track: its name, its kind, how a capture takes it, for a picture its pixel format, its fidelity and the
    quality a lossy one is kept at (0: the encoder's default), and the producer's fixed info of it, by name, JSON."""
    name: str
    kind: TrackKind
    role: CaptureRole
    pixel_format: PixelFormat | None = None
    fidelity: Fidelity | None = None
    quality: int = 0
    info: dict[str, Any] = field(default_factory=dict, compare=False)

    def matches(self, other: 'TrackHeader') -> bool:
        """The same track by name, kind and pixel format: what a player needs of a chunk's track."""
        return (self.name, self.kind, self.pixel_format) == (other.name, other.kind, other.pixel_format)

    def with_info(self, info: dict[str, Any]) -> 'TrackHeader':
        return TrackHeader(self.name, self.kind, self.role, self.pixel_format, self.fidelity, self.quality, info)

    def to_json(self) -> dict[str, Any]:
        values: dict[str, Any] = {'name': self.name, 'kind': self.kind.name, 'role': self.role.name}
        if self.kind == TrackKind.PICTURE:
            assert self.pixel_format is not None and self.fidelity is not None
            values |= {'pixel_format': self.pixel_format.name, 'fidelity': self.fidelity.name, 'quality': self.quality}
        return values | {'info': self.info}

    @staticmethod
    def from_json(values: dict[str, Any]) -> 'TrackHeader':
        """A header as `to_json` writes it. Raises KeyError or ValueError for one that is not."""
        kind: TrackKind = TrackKind[values['kind']]
        picture: bool = kind == TrackKind.PICTURE
        return TrackHeader(str(values['name']), kind, CaptureRole[values['role']],
                           PixelFormat[values['pixel_format']] if picture else None,
                           Fidelity[values['fidelity']] if picture else None,
                           int(values.get('quality', 0)) if picture else 0, dict(values.get('info') or {}))


def picture_header(name: str, role: CaptureRole, pixel_format: PixelFormat, fidelity: Fidelity, quality: int = 0) -> TrackHeader:
    return TrackHeader(name, TrackKind.PICTURE, role, pixel_format, fidelity, quality)


def line_header(name: str, role: CaptureRole) -> TrackHeader:
    return TrackHeader(name, TrackKind.LINE, role)


@dataclass(frozen=True)
class Sample:
    """An item a producer made of one camera's capture, on its way to the recorder: the camera, the capture time, its
    hand-over (None where `timestamp` is it), the tracks it fills, the bytes it holds while it waits, and the item."""
    cam_id: int
    timestamp: float
    arrival: float | None
    tracks: tuple[str, ...]
    item: Any
    nbytes: int = 0


@dataclass(frozen=True)
class LineSample:
    """A line track's sample as recorded: its capture time, its latency (its hand-over less its capture, s; None where
    it came with its capture) and its value, JSON."""
    timestamp: float
    latency: float | None
    value: Any


@dataclass(frozen=True)
class Picture:
    """A picture of a track as its producer encoded it, in its header's pixel format: a color one may be packed NV12,
    which needs saying because it is 2-D, as gray is."""
    image: np.ndarray
    nv12: bool = False


class TrackCodec(Protocol):
    """A producer's round trip: the headers of the tracks it was built with, the tracks each kind of item fills, where an item of it goes (`samples`, on
    the producer's thread, no work), each sample's pictures and lines and the fixed info of its picture tracks
    (`encode`, `info`, on the recorder's thread), and a played capture's samples back into its items (`decode`, on the
    player's). A line is JSON; an encode that raises drops its capture."""

    @property
    def headers(self) -> list[TrackHeader]: ...

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        """The tracks each kind of its items fills, as its samples name them."""
        ...

    def samples(self, item: Any) -> list[Sample]: ...

    def encode(self, sample: Sample) -> dict[str, Picture | Any]: ...

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]: ...

    def decode(self, capture: 'Capture') -> list[Any]: ...
