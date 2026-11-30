"""Whose poses the app runs with: the setting's, or the PC's where the setting's are not there; and what the camera's
need of the other settings."""

import logging

from modules.camera import ModelChain

from ..settings import PoseProducerType

logger = logging.getLogger(__name__)

POSE_CHAINS: tuple[ModelChain, ...] = (ModelChain.ONE_MODEL, ModelChain.TWO_MODELS)     # the chains with keypoints


def running_producer_type(saved: PoseProducerType, replaying: bool) -> PoseProducerType:
    """The producer that runs for `pose_producer`; without a recording played on the PC (`replaying`) `RECORDED` is the
    PC's pose model, warned of."""
    if saved == PoseProducerType.RECORDED and not replaying:
        logger.warning("pose_producer RECORDED has no recording to take the poses from: the PC's pose model makes them")
        return PoseProducerType.PC
    return saved


def camera_picks(producer: PoseProducerType, replaying: bool, chain: ModelChain) -> bool:
    """Whether the camera picks the players: with its poses, where it crops them (`TWO_MODELS`). `ONE_MODEL` poses
    everybody, and a recording played on the PC names no slots."""
    return producer == PoseProducerType.CAMERA and not replaying and chain == ModelChain.TWO_MODELS


def require_camera_poses(producer: PoseProducerType, replaying: bool, chain: ModelChain, host_detecting: bool) -> None:
    """Refuses, with an error that names both settings, the camera's poses where the camera makes none, and beside the
    PC detector: its players' device ids are the SORT tracker's, so the keypoints would match nobody. A recording played
    on the PC (`replaying`) brings its own keypoints, whatever the chain."""
    if producer != PoseProducerType.CAMERA:
        return
    if not replaying and chain not in POSE_CHAINS:
        names: str = ' or '.join(c.name for c in POSE_CHAINS)
        raise ValueError(f'pose_producer CAMERA takes the poses of the camera, which makes none with model_chain {chain.name}: '
                         f'set model_chain to {names}')
    if host_detecting:
        raise ValueError("pose_producer CAMERA takes the camera's players, where person_detector.enabled finds its own: "
                         "turn one of the two off")
