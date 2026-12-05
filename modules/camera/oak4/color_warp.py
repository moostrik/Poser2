"""The models' copy of the color frame, straightened on the camera: the reprojection and the mirror as one perspective
transform, the `ImageManip`s that make it, and the config that holds it (OAK4.md, tilt correction)."""

from dataclasses import dataclass

import depthai as dai
import numpy as np

from ..geometry import PerspectiveReprojection, Reprojection

# An exact identity is no transform to the node, which then wrote nothing into an NV12 frame (depthai 3.12.2): the
# matrix keeps this much perspective, far below a pixel.
MIN_PERSPECTIVE: float = 1e-9

STRIDE_ROOM: int = 256          # px a side of the frame the node makes may be padded by


@dataclass(frozen=True)
class Warp:
    """How the camera straightens its models' copy of one frame: by its reprojection, then mirrored; without one, mirrored or as it is."""
    reprojection: Reprojection | None
    mirror: bool

    def size(self, size: tuple[int, int]) -> tuple[int, int]:
        """The size it makes a frame of `size`."""
        return self.reprojection.size if self.reprojection is not None else size

    def matrix(self, size: tuple[int, int]) -> np.ndarray:
        """What the node transforms a frame of `size` by, 3x3: a source pixel to its place in the straight image, pixels
        counted at their centers."""
        homography: np.ndarray = np.eye(3)                              # a straight pixel to the source's
        if self.reprojection is not None:
            assert isinstance(self.reprojection, PerspectiveReprojection)   # `check_projection` refuses a cylinder
            homography = self.reprojection.homography()
        if self.mirror:
            homography = homography @ np.array([[-1.0, 0.0, self.size(size)[0]], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        matrix: np.ndarray = _shift(-0.5) @ np.linalg.inv(homography) @ _shift(0.5)
        matrix /= matrix[2, 2]
        if np.allclose(matrix, np.eye(3), rtol=0.0, atol=MIN_PERSPECTIVE):
            matrix[2, 0] = MIN_PERSPECTIVE
        return matrix


def _shift(distance: float) -> np.ndarray:
    return np.array([[1.0, 0.0, distance], [0.0, 1.0, distance], [0.0, 0.0, 1.0]])


def warp_config(warp: Warp, size: tuple[int, int]) -> dai.ImageManipConfig:
    """The whole config that warps a frame of `size`."""
    config = dai.ImageManipConfig()
    _set_warp(config, warp, size)
    return config


def _set_warp(config: dai.ImageManipConfig, warp: Warp, size: tuple[int, int]) -> None:
    """Into a config that holds nothing yet: the transform, cut at the straight image's size, BGR, black outside."""
    width, height = warp.size(size)
    config.addTransformPerspective([float(value) for value in warp.matrix(size).reshape(-1)])
    config.addCrop(0, 0, width, height)
    config.setOutputSize(width, height)
    config.setOutputCenter(False)           # the transform's own place: centered, the picture would be moved to the middle
    config.setBackgroundColor(0, 0, 0)
    config.setFrameType(dai.ImgFrame.Type.BGR888i)


@dataclass
class ColorWarpNodes:
    """The warp's ends in the pipeline: the frames in, NV12, the frames out, BGR, the BGR frames between its nodes, and
    its configs."""
    frames: dai.Node.Input
    bgr: dai.Node.Input
    configs: dai.Node.Input
    out: dai.Node.Output


def add_color_warp(pipeline: dai.Pipeline, warp: Warp, size: tuple[int, int]) -> ColorWarpNodes:
    """The nodes that straighten a frame of `size`, by this warp until a config comes: the frame as BGR, then the
    transform, as a perspective transform of an NV12 frame misplaces its chroma, whatever the backend and the type out
    (depthai 3.12.2); both on the GPU."""
    width, height = size
    to_bgr: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    to_bgr.initialConfig.setFrameType(dai.ImgFrame.Type.BGR888i)
    to_bgr.setMaxOutputFrameSize((width + STRIDE_ROOM) * (height + STRIDE_ROOM) * 3)
    transform: dai.node.ImageManip = pipeline.create(dai.node.ImageManip)
    _set_warp(transform.initialConfig, warp, size)
    transform.setMaxOutputFrameSize((width + STRIDE_ROOM) * (height + STRIDE_ROOM) * 3)
    to_bgr.out.link(transform.inputImage)
    for manip in (to_bgr, transform):
        manip.setBackend(dai.ImageManipProperties.Backend.GPU)
    for frames in (to_bgr.inputImage, transform.inputImage):    # the newest frame: what waited at the start would wait on
        frames.setBlocking(False)
        frames.setMaxSize(1)
    return ColorWarpNodes(to_bgr.inputImage, transform.inputImage, transform.inputConfig, transform.out)
