"""A Matroska file's first attachment, read from the file itself: ffmpeg writes it before the frames."""

from pathlib import Path
from typing import BinaryIO

SEGMENT: int = 0x18538067
CLUSTER: int = 0x1F43B675           # the first frames: an attachment comes before it
ATTACHMENTS: int = 0x1941A469
ATTACHED_FILE: int = 0x61A7
FILE_DATA: int = 0x465C

CONTAINERS: frozenset[int] = frozenset({SEGMENT, ATTACHMENTS, ATTACHED_FILE})      # the elements gone into


def _element(file: BinaryIO) -> tuple[int, int] | None:
    """The next element's id and its size; None at the file's end or at what is no element."""
    first: bytes = file.read(1)
    if not first or first[0] < 0x10:            # an id is at most 4 bytes long
        return None
    id_length: int = 9 - first[0].bit_length()
    identity: bytes = first + file.read(id_length - 1)
    size_first: bytes = file.read(1)
    if len(identity) < id_length or not size_first or size_first[0] == 0:
        return None
    size_length: int = 9 - size_first[0].bit_length()
    rest: bytes = file.read(size_length - 1)
    if len(rest) < size_length - 1:
        return None
    marker: int = 1 << (7 * size_length)        # the length's bit, above the size's own
    return int.from_bytes(identity, 'big'), int.from_bytes(size_first + rest, 'big') & (marker - 1)


def read_attachment(path: Path) -> bytes | None:
    """The bytes of the file's first attachment; None where its frames, or its end, come first. Raises OSError for a
    file that cannot be read."""
    with path.open('rb') as file:
        while (element := _element(file)) is not None:
            identity, size = element
            if identity == CLUSTER:
                return None
            if identity == FILE_DATA:
                data: bytes = file.read(size)
                return data if len(data) == size else None      # cut short
            if identity not in CONTAINERS:
                file.seek(size, 1)
    return None
