"""A track of a recording and the protocol of the producer that makes it: what the track is (`TrackHeader`), an item on
its way to the recorder (`Sample`), and the producer's round trip of its items into its tracks' pictures and rows and
back (`TrackCodec`)."""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from modules.video import Fidelity, PixelFormat

if TYPE_CHECKING:
    from .capture import Capture


class TrackKind(IntEnum):
    """A track of pictures, an `.mp4` of its own, or of rows, a `.csv` of its own."""
    PICTURE = 0
    LINE = 1


class CaptureRole(IntEnum):
    """How a capture takes a track: its item completes the capture, or follows it, a later one ending the wait."""
    COMPLETES = 0
    FOLLOWS = 1


@dataclass(frozen=True)
class TrackHeader:
    """One track: its name, its kind, how a capture takes it, for a picture its pixel format, its fidelity and the
    quality a lossy one is kept at (0: the encoder's default), for a line its columns, and the producer's fixed info of
    it, by name, JSON."""
    name: str
    kind: TrackKind
    role: CaptureRole
    pixel_format: PixelFormat | None = None
    fidelity: Fidelity | None = None
    quality: int = 0
    columns: tuple[str, ...] = ()
    info: dict[str, Any] = field(default_factory=dict, compare=False)

    def matches(self, other: 'TrackHeader') -> bool:
        """The same track by name, kind and pixel format: what a player needs of a chunk's track."""
        return (self.name, self.kind, self.pixel_format) == (other.name, other.kind, other.pixel_format)

    def with_info(self, info: dict[str, Any]) -> 'TrackHeader':
        return TrackHeader(self.name, self.kind, self.role, self.pixel_format, self.fidelity, self.quality, self.columns, info)

    def to_json(self) -> dict[str, Any]:
        values: dict[str, Any] = {'name': self.name, 'kind': self.kind.name, 'role': self.role.name}
        if self.kind == TrackKind.PICTURE:
            assert self.pixel_format is not None and self.fidelity is not None
            values |= {'pixel_format': self.pixel_format.name, 'fidelity': self.fidelity.name, 'quality': self.quality}
        else:
            values |= {'columns': list(self.columns)}
        return values | {'info': self.info}

    @staticmethod
    def from_json(values: dict[str, Any]) -> 'TrackHeader':
        """A header as `to_json` writes it. Raises KeyError or ValueError for one that is not."""
        kind: TrackKind = TrackKind[values['kind']]
        picture: bool = kind == TrackKind.PICTURE
        return TrackHeader(str(values['name']), kind, CaptureRole[values['role']],
                           PixelFormat[values['pixel_format']] if picture else None,
                           Fidelity[values['fidelity']] if picture else None,
                           int(values.get('quality', 0)) if picture else 0,
                           () if picture else tuple(str(column) for column in values['columns']), dict(values.get('info') or {}))


def picture_header(name: str, role: CaptureRole, pixel_format: PixelFormat, fidelity: Fidelity, quality: int = 0) -> TrackHeader:
    return TrackHeader(name, TrackKind.PICTURE, role, pixel_format, fidelity, quality)


def line_header(name: str, role: CaptureRole, columns: tuple[str, ...]) -> TrackHeader:
    return TrackHeader(name, TrackKind.LINE, role, columns=columns)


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


Row = dict[str, Any]
"""A line track's row: its cells by column. A producer writes numbers, text and None, NaN for a number that is missing;
it reads them back as text, empty for None and NaN (`read_float`, `read_int`)."""


@dataclass(frozen=True)
class LineSample:
    """A line track's sample as recorded: its capture time, its latency (its hand-over less its capture, s; None where
    it came with its capture) and its rows, none for a sample with nobody in it."""
    timestamp: float
    latency: float | None
    rows: list[Row]


@dataclass(frozen=True)
class Picture:
    """A picture of a track as its producer encoded it, in its header's pixel format: a color one may be packed NV12,
    which needs saying because it is 2-D, as gray is."""
    image: np.ndarray
    nv12: bool = False


class TrackCodec(Protocol):
    """A producer's round trip: the headers of the tracks it was built with, its line tracks' columns among them, the
    tracks each kind of item fills, where an item of it goes (`samples`, on the producer's thread, no work), each
    sample's pictures and rows and the fixed info of its picture tracks (`encode`, `info`, on the recorder's thread),
    and a played capture's samples back into its items (`decode`, on the player's). An encode that raises drops its
    capture."""

    @property
    def headers(self) -> list[TrackHeader]: ...

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        """The tracks each kind of its items fills, as its samples name them."""
        ...

    def samples(self, item: Any) -> list[Sample]: ...

    def encode(self, sample: Sample) -> dict[str, Picture | list[Row]]: ...

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]: ...

    def decode(self, capture: 'Capture') -> list[Any]: ...
