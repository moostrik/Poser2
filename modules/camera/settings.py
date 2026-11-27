"""A camera's settings and readings, and a rig camera's on top: its mount and lens."""

from enum import IntEnum

from modules.settings import BaseSettings, Field, Group, Widget


class Projection(IntEnum):
    """The straight image's projection, chosen by use: a panorama whose column is a bearing, or one view with
    straight lines straight."""
    CYLINDRICAL = 0
    PERSPECTIVE = 1


class ReprojectionPlacement(IntEnum):
    """Where a camera's frame is straightened: on the camera, as a device mesh, or on the PC, as a GPU grid in the
    uploader."""
    DEVICE = 0
    HOST = 1


class ModelChain(IntEnum):
    """The models on the camera."""
    OFF = 0             # no model on the camera: frames only
    DETECTOR = 1        # a YOLO detector: boxes only
    ONE_MODEL = 2       # YOLOv8-pose: boxes and keypoints in one pass
    TWO_MODELS = 3      # a detector, then a pose model on each player's crop


def require_model_chain(chain: ModelChain, runs: set[ModelChain], camera: str) -> None:
    """Refuses, with an error that names it, a chain other than those `camera` runs."""
    if chain not in runs:
        names: str = ', '.join(c.name for c in sorted(runs))
        raise ValueError(f'{camera}: model_chain {chain.name} is not built; it runs {names} only')


def require_placement(placement: ReprojectionPlacement, runs: ReprojectionPlacement, camera: str) -> None:
    """Refuses, with an error that names it, a placement other than the one `camera` runs."""
    if placement != runs:
        raise ValueError(f'{camera}: reprojection_placement {placement.name} is not built; it straightens its frames '
                         f'on the {"device (DEVICE)" if runs == ReprojectionPlacement.DEVICE else "PC (HOST)"} only')


class CameraReadings(BaseSettings):
    """What every camera reports back: the rate its frames arrive at. Read-only; a backend fills it."""
    video_fps:        Field[float] = Field(0.0, access=Field.READ, description="Video FPS")
    video_min_fps:    Field[float] = Field(0.0, access=Field.READ, description="Lowest momentary video rate: 1 / the worst gap between frames (fps)")
    video_latency:    Field[float] = Field(0.0, access=Field.READ, unit="ms", description="Frame capture to arrival on the PC")


class RigCameraReadings(CameraReadings):
    """What a rig camera reports back about itself, for setting the rig up, and `roll_offset`, which corrects
    its roll reading."""
    cpu:              Field[float] = Field(0.0, access=Field.READ, newline=True, unit="%", description="Camera CPU use, all cores")
    memory:           Field[float] = Field(0.0, access=Field.READ, unit="%", description="Camera memory in use")
    temperature:      Field[float] = Field(0.0, access=Field.READ, unit="°C", description="Camera chip temperature, average")
    link:             Field[str]   = Field("", access=Field.READ, description="How the camera reaches the PC; empty while closed")
    tracker_fps:      Field[float] = Field(0.0, access=Field.READ, newline=True, description="Tracker updates/s")
    tracker_latency:  Field[float] = Field(0.0, access=Field.READ, unit="ms", description="Frame capture to the tracklets' arrival on the PC")
    tracklets:      Field[int]   = Field(0, access=Field.READ, description="Active tracklets")
    dropped_tracklets: Field[int] = Field(0, access=Field.READ, description="Tracklet messages handed on without their keypoints, since the start")
    depth_fps:        Field[float] = Field(0.0, access=Field.READ, description="Depth FPS")
    depth_latency:    Field[float] = Field(0.0, access=Field.READ, unit="ms", description="Frame capture to the depth's arrival on the PC")
    dropped_depth:  Field[int]   = Field(0, access=Field.READ, description="Video frames sent without their depth, and depth without its frame, since the start")
    dropped_clips:  Field[int]   = Field(0, access=Field.READ, description="Clip frames dropped before the device took them, since the start")
    # The mount as the board reports it: NaN until measured, and on a board without an IMU.
    tilt_measured:  Field[float] = Field(float('nan'), access=Field.READ, description="Up-tilt (°) from the camera's own IMU")
    roll_measured:  Field[float] = Field(float('nan'), access=Field.READ, description="Roll (°) about the optical axis, `roll_offset` subtracted; holds the mount")
    # The reading the straight image is corrected for: NaN while nothing corrects it.
    tilt_corrected: Field[float] = Field(float('nan'), access=Field.READ, description="Up-tilt (°) the straight image is corrected for")
    roll_corrected: Field[float] = Field(float('nan'), access=Field.READ, description="Roll (°) past the mount the straight image is corrected for")
    # No min/max, so the panel shows a number box: it is typed in or zeroed, never dragged.
    roll_offset:    Field[float] = Field(0.0, description="What this camera reads when level (°). Corrects the reading, not the image")
    fov_factory:    Field[float] = Field(float('nan'), access=Field.READ, description="Horizontal field (°) this unit's own calibration spans across the frame")
    lens_error:     Field[float] = Field(float('nan'), access=Field.READ, description="Largest bearing error (°) this unit has under the shared lens")


class CameraSettings(BaseSettings):
    """The camera as every app knows it: its mount, its mirror and its readings; a backend's settings extend it."""
    mount:         Field[int]   = Field(0, min=0, max=270, step=90, access=Field.INIT,
                                         description="Camera turned about its lens axis (°): 0, 90, 180 or 270")
    mirror:         Field[bool]  = Field(False, access=Field.INIT, description="Mirror the straight image left to right")
    projection:     Field[Projection] = Field(Projection.PERSPECTIVE, access=Field.INIT,
                                         description="Straight image: CYLINDRICAL, a column a bearing; PERSPECTIVE, straight lines straight")
    reprojection_placement: Field[ReprojectionPlacement] = Field(ReprojectionPlacement.HOST, access=Field.INIT,
                                         description="Where the frame is straightened: DEVICE, on the camera; HOST, on the PC")

    readings:     Group[CameraReadings]     = Group(CameraReadings)


class RigCameraSettings(CameraSettings):
    """A camera of a tracking rig, as the tracker and the render know it: its rate, its mount, its lens and its
    readings."""
    fps:            Field[float] = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Camera FPS")
    # Relayed down from the camera group so the warp can turn a tilt into pixels.
    fov:          Field[float] = Field(127.0, access=Field.INIT,
                                         description="Azimuth span (°) of the delivered frame, quoted for the full sensor width")
    # The lens itself (CAMERA.md, the lens), shared by an installation's cameras; 0 / 0 / 0 takes the lens as `fov`.
    lens_fov:       Field[float] = Field(0.0, access=Field.INIT, step=0.1,
                                         description="Field (°) the lens spans across the full sensor width; 0 = same as fov")
    lens_center_x:  Field[float] = Field(0.0, access=Field.INIT, step=0.5,
                                         description="Optical center offset from the frame center (px), full sensor mode")
    lens_center_y:  Field[float] = Field(0.0, access=Field.INIT, step=0.5,
                                         description="Optical center offset from the frame center (px), positive = down")
    view_tilt:      Field[float] = Field(0.0, access=Field.INIT,
                                         description="Where the straight image looks (°), positive = up; sizes a warped frame")
    tilt_correction: Field[bool] = Field(True, access=Field.INIT,
                                         description="Straighten the frames for the IMU's tilt and roll; off: the view at view_tilt, roll 0")
    # A device warp's calibration: the IMU's raw reading Straighten took, the roll before `roll_offset` and holding
    # the mount; 0 and 0 until it is pressed.
    tilt_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                         description="Up-tilt (°) the device warp undoes, from the IMU at Straighten")
    roll_calibrated: Field[float] = Field(0.0, access=Field.READWRITE,
                                         description="Roll (°) the device warp undoes, from the IMU at Straighten, the mount held")
    straighten:     Field[bool]  = Field(False, widget=Widget.button,
                                         description="Rebuild the warp from the current IMU reading (reopens the camera)")
    model_chain:    Field[ModelChain] = Field(ModelChain.DETECTOR, access=Field.INIT,
                                         description="Models on the camera: none, a detector alone, one pose model, or a detector and a pose model on each crop")

    readings:     Group[RigCameraReadings]  = Group(RigCameraReadings)
