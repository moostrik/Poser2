"""Projection between a camera's own frame and the world seen from the fixture axis.

A camera's column (local angle) to world azimuth and back (`camera_local_to_azimuth`,
`azimuth_to_camera_x`, one triangle), camera distance to center distance, and the frame's rows to
elevation and back. The camera sits `camera_radius` out from the fixture axis, facing outward; a
point at camera bearing θ and camera distance d is seen from the center at φ, by the law of sines:

    sin(θ - φ) = r · sin(φ) / d

The depth, `depth_radius`, is the caller's assumption. Every length is a radius from the fixture
axis.
"""

import math


# Float slack (degrees) the field test admits at the frame edge before it clamps.
_EDGE_TOLERANCE: float = 1e-6


def camera_azimuth(cam_id: int, target_fov: float) -> float:
    """World azimuth (degrees) a camera's optical axis points at, `target_fov * (cam_id + 0.5)`; the
    seams lie between, at multiples of `target_fov`."""
    return target_fov * (cam_id + 0.5)


def wrap180(angle: float) -> float:
    """An angle difference folded into [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def focus_distance(bearing: float, camera_radius: float, depth_radius: float) -> float:
    """Distance (m) from a camera to a cylinder of radius `depth_radius`, `bearing` (degrees,
    measured at the rig center) off its axis; the law of cosines."""
    b: float = math.radians(bearing)
    d2: float = camera_radius * camera_radius + depth_radius * depth_radius \
        - 2.0 * camera_radius * depth_radius * math.cos(b)
    return math.sqrt(max(0.0, d2))


def camera_bearing(center_bearing: float, camera_radius: float, distance: float) -> float:
    """The bearing (degrees) off a camera's own axis of a point the center sees `center_bearing`
    off that axis, `distance` m from the camera: `theta = phi + asin(r · sin(phi) / d)`."""
    if camera_radius <= 0.0 or distance <= 1e-9:
        return center_bearing
    ratio: float = camera_radius * math.sin(math.radians(center_bearing)) / distance
    return center_bearing + math.degrees(math.asin(max(-1.0, min(1.0, ratio))))


def azimuth_to_camera_x(azimuth: float, cam_id: int, cam_fov: float, target_fov: float,
                        camera_radius: float, depth_radius: float) -> float | None:
    """The normalized column of camera `cam_id` showing this world azimuth at `depth_radius`, or None
    outside that camera's field (tested on the camera bearing)."""
    phi: float = wrap180(azimuth - camera_azimuth(cam_id, target_fov))
    distance: float = focus_distance(phi, camera_radius, depth_radius)
    theta: float = camera_bearing(phi, camera_radius, distance)

    local: float = theta + cam_fov / 2.0
    if local < -_EDGE_TOLERANCE or local > cam_fov + _EDGE_TOLERANCE:
        return None
    return max(0.0, min(1.0, local / cam_fov))


def camera_local_to_azimuth(local: float, cam_id: int, cam_fov: float, target_fov: float,
                            camera_radius: float, depth_radius: float) -> float:
    """The world azimuth a camera's own column (`local`, degrees) points at, at `depth_radius`.

    The inverse of `azimuth_to_camera_x` (times `cam_fov`). A point at camera bearing
    `θ = local - cam_fov/2` on the cylinder of radius `R` is `d` away:

        d = -r·cos θ + √(R² - r²·sin² θ)        (law of cosines)
        φ = atan2(d·sin θ, d·cos θ + r)          (its bearing from the center)

    At `camera_radius = 0` this is the plain offset `target_fov * cam_id + local -
    (cam_fov - target_fov) / 2` that defines the azimuth frame.
    """
    theta: float = math.radians(local - cam_fov / 2.0)
    phi: float = local - cam_fov / 2.0
    radius: float = max(0.0, depth_radius)
    if camera_radius > 0.0 and radius > 0.0:
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        root: float = radius * radius - camera_radius * camera_radius * sin_t * sin_t
        distance: float = -camera_radius * cos_t + math.sqrt(max(0.0, root))
        if distance > 1e-9:
            phi = math.degrees(math.atan2(distance * sin_t, distance * cos_t + camera_radius))
    return (camera_azimuth(cam_id, target_fov) + phi) % 360.0


def center_distance(bearing: float, cam_distance: float, camera_radius: float) -> float:
    """A player's horizontal distance (m) from the rig center, at `bearing` (degrees, at the camera,
    off its own axis) and `cam_distance` from the camera: `|(d·cos b + r, d·sin b)|`."""
    theta: float = math.radians(bearing)
    x: float = cam_distance * math.cos(theta) + camera_radius
    y: float = cam_distance * math.sin(theta)
    return math.hypot(x, y)


def row_from_elevation(elevation: float, horizon_row: float, focal_rows: float) -> float:
    """Normalised frame row (0 = top) of an elevation (degrees) at the camera.

    The delivered frame's rows are the tangent of elevation: `row = horizon_row - focal_rows *
    tan(e)`, with `horizon_row` the normalised row of elevation 0 (which may fall outside 0..1)
    and `focal_rows` the focal length in frame heights. Transcribed into `panoramic_stitch.frag`.
    """
    return horizon_row - focal_rows * math.tan(math.radians(elevation))


def elevation_from_row(row: float, horizon_row: float, focal_rows: float) -> float:
    """The inverse of `row_from_elevation`: a normalised frame row to an elevation (degrees)."""
    if focal_rows <= 0.0:
        return 0.0
    return math.degrees(math.atan((horizon_row - row) / focal_rows))


def row_model(angle_bottom: float, angle_top: float) -> tuple[float, float]:
    """(horizon_row, focal_rows) of a frame whose bottom row is at `angle_bottom` and top row at
    `angle_top` (degrees from eye level) — the row model, rebuilt from the frame's two edges.

    Exact: `focal_rows = 1 / (tan(top) - tan(bottom))` and `horizon_row = focal_rows · tan(top)`.
    """
    tan_top: float = math.tan(math.radians(angle_top))
    span: float = tan_top - math.tan(math.radians(angle_bottom))
    if span < 1e-9:
        return 0.5, 1e-6
    focal_rows: float = 1.0 / span
    return focal_rows * tan_top, focal_rows
