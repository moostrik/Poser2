"""The top-down pose models the PC and the OAK4 run."""

from enum import IntEnum


class PoseModel(IntEnum):
    """RTMPose in two sizes."""
    RTMPOSE_L = 0       # 288x384
    RTMPOSE_M = 1       # 192x256
