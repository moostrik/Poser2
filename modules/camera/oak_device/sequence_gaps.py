"""The numbers missing from a device's rising message numbers: each one skipped is a frame dropped on the way."""

import logging

logger = logging.getLogger(__name__)


class SequenceGaps:
    """One stream's message numbers, one open long: each number that comes is checked against the one before it. The
    first number is logged; with `first` it also counts the numbers before it, else the count starts from it."""

    def __init__(self, name: str, first: int | None = None) -> None:
        self.name: str = name                   # the stream, in the log
        self.first: int | None = first          # the number the stream starts at, where the sender numbers it
        self._last: int | None = None

    def count(self, sequence: int) -> int:
        """The numbers skipped since the last one, from the number of the message that came now."""
        last: int | None = self._last
        self._last = sequence
        if last is None:
            logger.info(f'{self.name}: first message is number {sequence}')
            return max(sequence - self.first, 0) if self.first is not None else 0
        return max(sequence - last - 1, 0)
