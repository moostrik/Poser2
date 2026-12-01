"""A pose whose points are missing, as every producer of poses hands it on."""

from modules.pose import Frame, Points2D, replace


def without_points(pose: Frame) -> Frame:
    """The pose with its points NaN and score 0.0."""
    return replace(pose, {Points2D: Points2D.create_dummy()})
