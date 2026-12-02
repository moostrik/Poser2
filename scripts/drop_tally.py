"""DropTally: a probe's drops per stage over its run, added up from the drop warnings' log lines."""

import logging

LOGGER: str = "modules.utils.drop_warning"     # the logger every DropWarning warns on


class DropTally(logging.Handler):
    """While attached to the drop warnings' logger, each "<stage> <reason>: <n> dropped" line adds n under its stage and
    reason. Drops not warned of yet, of the last second before a read, are left out."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.counts: dict[str, int] = {}
        self._logger: logging.Logger = logging.getLogger(LOGGER)

    def attach(self) -> None:
        self._logger.addHandler(self)

    def detach(self) -> None:
        self._logger.removeHandler(self)

    def emit(self, record: logging.LogRecord) -> None:
        stage, count = record.args if isinstance(record.args, tuple) else ('', 0)
        self.counts[str(stage)] = self.counts.get(str(stage), 0) + int(count)  # pyright: ignore[reportArgumentType]
