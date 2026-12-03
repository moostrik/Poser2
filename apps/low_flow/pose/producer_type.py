"""Whose poses the app runs with: the setting's, or the PC's where the setting's are not there; and what runs on the
camera and on the PC for them."""

import logging

from modules.camera import ReprojectionPlacement
from modules.camera.oak4 import ModelChain

from ..settings import PoseProducerType

logger = logging.getLogger(__name__)


def running_producer_type(saved: PoseProducerType, replaying: bool) -> PoseProducerType:
    """The producer that runs for `pose_producer`; without a recording played on the PC (`replaying`) `RECORDED` is the
    PC's pose model, warned of."""
    if saved == PoseProducerType.RECORDED and not replaying:
        logger.warning("pose_producer RECORDED has no recording to take the poses from: the PC's pose model makes them")
        return PoseProducerType.PC
    return saved


def model_chain(producer: PoseProducerType) -> ModelChain:
    """The models on the camera, live and fed: where its poses are taken the persons, their poses and their masks,
    else none."""
    return ModelChain.POSES_MASKS_L if producer == PoseProducerType.CAMERA else ModelChain.OFF


def camera_masks(producer: PoseProducerType, replaying: bool) -> bool:
    """Whether the players' masks are the camera's, with its poses; a recording holds none, so a replay's are RVM's."""
    return producer == PoseProducerType.CAMERA and not replaying


def reprojection_placement(producer: PoseProducerType) -> ReprojectionPlacement:
    """Where the models' frames are straightened: where the poses are made."""
    return ReprojectionPlacement.CAMERA if producer == PoseProducerType.CAMERA else ReprojectionPlacement.PC


def host_detects(producer: PoseProducerType) -> bool:
    """Whether the PC detector finds the players; else the camera does, or the recording its poses are of."""
    return producer != PoseProducerType.CAMERA


def plays_poses(producer: PoseProducerType, replaying: bool) -> bool:
    """Whether the poses are the recording's: asked for, or in replay the camera's, which a recording holds as its poses."""
    return producer == PoseProducerType.RECORDED or (producer == PoseProducerType.CAMERA and replaying)


def camera_picks(producer: PoseProducerType, replaying: bool) -> bool:
    """Whether the camera picks the players, its tracking the only one: with its poses, live or fed. A replay's players
    are the PC tracker's, of the recorded tracklets."""
    return producer == PoseProducerType.CAMERA and not replaying
