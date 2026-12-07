"""ViewWindow: the window the view cuts from the camera image, following the player's pose."""

# Standard library imports
import math
import numpy as np
from dataclasses import dataclass

# Local application imports
from modules.board import HasFrames
from modules.flow import fixed_window
from modules.pose import Frame, Points2D, PointLandmark, BBox
from modules.render import DataCache
from modules.utils import Rect, Point2f, Quad
from modules.gl import Texture
from ....settings import ViewWindowSettings, SnapPoint, Stage


@dataclass
class CamGeometry:
    """Camera rendering geometry."""
    crop_roi: Rect
    rotation: float
    rotation_center: Point2f


class ViewWindow:
    """The window of the camera image the view shows, placed from the player's pose by its anchor points (the
    shoulders' and the hips' midpoints), or a fixed window; and the pose's points in it. It draws nothing; the view's
    crop and mask, the foreground and the center pose read it. Image coordinates are normalized per axis, so
    `cam_texture`'s aspect is what turns them into true proportions.
    """

    def __init__(self, cam_id: int, board: HasFrames, cam_texture: Texture, settings: ViewWindowSettings | None = None, fov: float = 0.0) -> None:
        """`fov` is the camera image's horizontal field of view (degrees), for `view_span`; 0 for a camera without depth."""
        self._cam_id: int = cam_id
        self._board: HasFrames = board
        self._cam_texture: Texture = cam_texture
        self._image_span: float = 2.0 * math.tan(math.radians(fov) / 2.0)     # metres the camera image spans per metre of depth
        self._data_cache: DataCache[Frame] = DataCache[Frame]()

        # Configuration
        self.settings: ViewWindowSettings = settings or ViewWindowSettings()
        self._stage: Stage | None = None     # the stage the show hands; None: the user's

        # Geometry results
        self._cam_geometry: CamGeometry = CamGeometry(
            Rect(0.0, 0.0, 1.0, 1.0), 0.0, Point2f(0.5, 0.3)
        )
        self._transformed_points: Points2D | None = None

        # Last valid pin midpoint (bbox-relative), held when the selected
        # snap point is momentarily lost (e.g. feet out of frame).
        self._last_pin_mid: Point2f | None = None
        self._last_snap_point: SnapPoint | None = None

    @property
    def present(self) -> bool:
        """Whether valid pose data exists."""
        return self._data_cache.has_data

    @property
    def lost(self) -> bool:
        """Whether the view was lost since last update: the pose went, while the view follows it."""
        return self.settings.follow_pose and self._data_cache.lost

    @property
    def ready(self) -> bool:
        """Whether the view is defined: placed by a pose while following it, always when fixed."""
        if self.settings.follow_pose:
            return self._transformed_points is not None
        return self._cam_texture.allocated

    @property
    def image_geometry(self) -> CamGeometry:
        """Camera rendering geometry (crop ROI, rotation, rotation center)."""
        return self._cam_geometry

    @property
    def view_span(self) -> float:
        """The metres one width of the view spans per metre of depth: the crop's share of the camera
        image's field of view; 0 without a field of view."""
        return self._cam_geometry.crop_roi.width * self._image_span

    def depth_step(self, sample_size: tuple[float, float]) -> tuple[float, float]:
        """The uv between two samples in the view, for a texture on the camera image whose samples are
        `sample_size` (uv) apart; (0, 0) while the view has no size."""
        crop: Rect = self._cam_geometry.crop_roi
        if crop.width <= 0.0 or crop.height <= 0.0:
            return (0.0, 0.0)
        return (sample_size[0] / crop.width, sample_size[1] / crop.height)

    @property
    def placement(self) -> tuple:
        """What `place` depends on: the ROI, the rotation and its center, and the camera image's size."""
        image: CamGeometry = self._cam_geometry
        return (tuple(image.crop_roi), image.rotation, image.rotation_center.x, image.rotation_center.y,
                self._cam_texture.width, self._cam_texture.height)

    def place(self, points: Points2D, box: Rect) -> Points2D:
        """`points`, relative to their `box` on the camera image, in the view: turned as the view is, uv rows down."""
        image: CamGeometry = self._cam_geometry
        height: int = self._cam_texture.height
        aspect: float = self._cam_texture.width / height if height > 0 else 1.0
        return ViewWindow._transform_points(points, box, image.rotation_center, aspect, image.rotation, image.crop_roi)

    def source_quad(self, source: Texture, box: Rect | None = None) -> Quad:
        """The part of a texture that centers it, as `texture.draw`'s `src`: the view's ROI on the camera image turned
        about the rotation center, round in the camera image's pixels. A texture cut at `box` of the camera image (a
        crop, its mask) gets the same part in its own uv, so it lines up with the camera image."""
        image: CamGeometry = self._cam_geometry
        cam: Texture = self._cam_texture if self._cam_texture.height > 0 else source
        aspect: float = cam.width / cam.height if cam.height > 0 else 1.0
        quad: Quad = image.crop_roi.turned(image.rotation, image.rotation_center, aspect)
        if box is None or box.width <= 0.0 or box.height <= 0.0:
            return quad

        def in_box(point: Point2f) -> Point2f:
            return Point2f((point.x - box.x) / box.width, (point.y - box.y) / box.height)
        return Quad(in_box(quad.top_left), in_box(quad.top_right), in_box(quad.bottom_right), in_box(quad.bottom_left))

    @property
    def crop_pose_points(self) -> Points2D | None:
        """Pose points in crop space [0,1], or None if no pose."""
        return self._transformed_points

    def set_stage(self, stage: Stage) -> None:
        """Store the pose stage the view follows, in place of the user's `stage`, and show it in `stage_used`."""
        self._stage = stage
        if self.settings.stage_used != stage:
            self.settings.stage_used = stage

    def update(self) -> None:
        """Calculate anchor points and derived geometry from current pose."""
        stage: Stage = self._stage if self._stage is not None else self.settings.stage
        pose: Frame | None = self._board.get_frame(stage, self._cam_id)
        self._data_cache.set(pose)
        if not self.settings.follow_pose:
            self._update_fixed(pose)
            return
        if self._data_cache.idle:
            return

        if pose is None:
            self._transformed_points = None
            self._last_pin_mid = None
            return

        # Reconstruct the target (where the pinned point lands) from settings
        target = Point2f(self.settings.target_x, self.settings.target_y)

        # Get current body landmarks (bbox-relative coordinates)
        shoulder_mid = ViewWindow._get_midpoint(
            pose[Points2D], PointLandmark.left_shoulder, PointLandmark.right_shoulder
        )
        hip_mid = ViewWindow._get_midpoint(
            pose[Points2D], PointLandmark.left_hip, PointLandmark.right_hip
        )

        if not shoulder_mid or not hip_mid:
            self._transformed_points = None
            return

        # Select the pinned point (bbox-relative). Scale & rotation always come from
        # the torso (shoulder-hip); only the pinned position changes here.
        feet_mid = ViewWindow._get_midpoint(
            pose[Points2D], PointLandmark.left_ankle, PointLandmark.right_ankle
        )

        # Raw midpoint for the selected snap point (feet may be None this frame)
        if self.settings.snap_point == SnapPoint.HIPS:
            raw_pin = hip_mid
        elif self.settings.snap_point == SnapPoint.FEET:
            raw_pin = feet_mid
        else:
            raw_pin = shoulder_mid

        # Reset the held value when the user switches snap point
        if self.settings.snap_point != self._last_snap_point:
            self._last_pin_mid = None
            self._last_snap_point = self.settings.snap_point

        if raw_pin is not None:
            pin_mid = raw_pin
            self._last_pin_mid = raw_pin          # remember last good position
        elif self._last_pin_mid is not None:
            pin_mid = self._last_pin_mid          # hold last value (e.g. feet lost)
        else:
            pin_mid = hip_mid                     # cold start: no history yet

        # Calculate anchor points in image space (full image coordinates)
        bbox = pose[BBox].to_rect()
        anchor_top_img = shoulder_mid * bbox.size + bbox.top_left
        anchor_bot_img = hip_mid * bbox.size + bbox.top_left
        pin_img = pin_mid * bbox.size + bbox.top_left

        # Calculate camera-space geometry. Guard against a degenerate size
        # which would otherwise divide by zero when scaling.
        target_distance: float = self.settings.target_size
        if abs(target_distance) < 1e-6:
            self._transformed_points = None
            return
        cam_height: int = self._cam_texture.height
        cam_aspect: float = self._cam_texture.width / cam_height if cam_height > 0 else 1.0
        cam_rotation_img, distance, cam_crop_roi_img = ViewWindow._calculate_roi(
            anchor_top_img, anchor_bot_img, pin_img, target, target_distance, self.settings.dst_aspectratio, cam_aspect
        )
        if not self.settings.torso_upright:
            cam_rotation_img = 0.0

        self._cam_geometry = CamGeometry(crop_roi=cam_crop_roi_img, rotation=cam_rotation_img, rotation_center=pin_img)

        # Transform pose points using camera geometry (in image space)
        self._transformed_points = ViewWindow._transform_points(
            pose[Points2D], bbox, pin_img, cam_aspect, cam_rotation_img, cam_crop_roi_img
        )

    def _update_fixed(self, pose: Frame | None) -> None:
        """The fixed window of the camera image, whatever the pose; the pose only places its points in it."""
        cam_height: int = self._cam_texture.height
        if cam_height <= 0:
            return
        cam_aspect: float = self._cam_texture.width / cam_height
        s: ViewWindowSettings = self.settings
        window: Rect = fixed_window(s.fixed_x, s.fixed_y, s.fixed_height, s.dst_aspectratio, cam_aspect)
        center: Point2f = Point2f(s.fixed_x, s.fixed_y)

        self._cam_geometry = CamGeometry(crop_roi=window, rotation=0.0, rotation_center=center)

        if pose is None:
            self._transformed_points = None
            return
        bbox: Rect = pose[BBox].to_rect()
        self._transformed_points = ViewWindow._transform_points(pose[Points2D], bbox, center, cam_aspect, 0.0, window)

    @staticmethod
    def _get_midpoint(points: Points2D, left_landmark: PointLandmark, right_landmark: PointLandmark) -> Point2f | None:
        """Get midpoint between two landmarks if both are valid.

        Returns: Midpoint or None if either landmark is invalid
        """
        if points.get_valid(left_landmark) and points.get_valid(right_landmark):
            left = points.get_point2f(left_landmark)
            right = points.get_point2f(right_landmark)
            return (left + right) / 2
        return None

    @staticmethod
    def _calculate_roi(scale_top: Point2f, scale_bot: Point2f, pin_point: Point2f,
                      target: Point2f, target_distance: float,
                      output_aspect: float, cam_aspect: float = 1.0) -> tuple[float, float, Rect]:
        """Calculate rotation angle and ROI for cropping.

        Rotation and scale derive from the torso reference (scale_top -> scale_bot),
        while the ROI is positioned so that pin_point lands at target. The points and the
        ROI are normalized per axis; `cam_aspect` is the frame's width over its height.

        Returns: (rotation_angle, distance, roi_rect)
        """
        delta = scale_bot - scale_top
        rotation = math.atan2(delta.x * cam_aspect, delta.y)
        distance = math.hypot(delta.x * cam_aspect, delta.y)

        height = distance / target_distance
        width = height * output_aspect / cam_aspect

        roi = Rect(
            x=pin_point.x - width * target.x,
            y=pin_point.y - height * target.y,
            width=width,
            height=height
        )

        return rotation, distance, roi

    @staticmethod
    def _transform_points(points: Points2D, bbox: Rect, top: Point2f,
                          aspect: float, rotation: float, crop_roi: Rect) -> Points2D:
        """Transform pose points to crop-space coordinates [0,1]."""
        x_bbox, y_bbox = points.get_xy_arrays()

        # Convert from bbox-relative to image coordinates
        x = x_bbox * bbox.width + bbox.x
        y = y_bbox * bbox.height + bbox.y

        # Rotate around shoulder position, in the frame's true proportions
        dx = (x - top.x) * aspect
        dy = y - top.y

        cos_a, sin_a = np.cos(rotation), np.sin(rotation)
        x_rot = (cos_a * dx - sin_a * dy) / aspect + top.x
        y_rot = sin_a * dx + cos_a * dy + top.y

        # Convert to crop ROI space
        x_crop = (x_rot - crop_roi.x) / crop_roi.width
        y_crop = (y_rot - crop_roi.y) / crop_roi.height

        return Points2D.from_xy_arrays(x_crop, y_crop, points.scores)
