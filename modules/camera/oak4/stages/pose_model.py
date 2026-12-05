"""The pose model stage: the top-down pose model on each crop's picture, on the camera."""

from pathlib import Path

import depthai as dai

from .models import check_keypoints

NN_PROFILE: str = 'sustained_high_performance'     # the pose network's clocks: the chip's profile for continuous load


def add_pose_model(pipeline: dai.Pipeline, crops: dai.Node.Output, archive_path: Path) -> dai.Node.Output:
    """The top-down pose model at `archive_path` on each crop's picture (`add_pose_crop`), each crop's pose in order,
    on the chip's profile for continuous load; refused when its output is not the decoded points."""
    archive = dai.NNArchive(archive_path)
    check_keypoints(archive)
    network: dai.node.NeuralNetwork = pipeline.create(dai.node.NeuralNetwork).build(crops, archive)
    network.setBackendProperties({'performance_profile': NN_PROFILE})
    network.input.setBlocking(True)             # each crop has its pose
    return network.out
