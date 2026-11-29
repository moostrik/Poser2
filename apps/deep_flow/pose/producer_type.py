"""Whose poses the app runs with: the setting's, or the PC's where the setting's are not there."""

import logging

from ..settings import PoseProducerType

logger = logging.getLogger(__name__)


def running_producer_type(saved: PoseProducerType, replaying: bool) -> PoseProducerType:
    """The producer that runs for `pose_producer`; without a recording played on the PC (`replaying`) `RECORDED` is the
    PC's pose model, warned of."""
    if saved == PoseProducerType.RECORDED and not replaying:
        logger.warning("pose_producer RECORDED has no recording to take the poses from: the PC's pose model makes them")
        return PoseProducerType.PC
    return saved
