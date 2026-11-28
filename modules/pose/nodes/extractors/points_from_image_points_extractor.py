from ..nodes import FilterNode
from ...features import BBox, ImagePoints2D, Points2D
from ...frame import Frame, replace


class PointsFromImagePointsExtractor(FilterNode):
    """``Points2D`` from the pose's points in the image, counted in the pose's box: on a tick, the tick's image
    points set in the tick's box, so ``Points2D.to_image`` with that box gives the image points back. A pose
    without a valid box has no points."""

    def process(self, pose: Frame) -> Frame:
        rect = pose[BBox].to_rect_or_none()
        points = pose[ImagePoints2D].to_box(rect) if rect is not None else Points2D.create_dummy()
        return replace(pose, {Points2D: points})
