from modules.camera import CameraResolution
from modules.settings import BaseSettings, Field, Group, Widget


class SeamSettings(BaseSettings):
    """When two cameras' views of a seam are one player, where a player may be born, and which view
    speaks for them; in degrees of world azimuth, a fraction of a measured height and seconds."""
    dead_zone: Field[float] = Field(5.0, min=0.0, max=20.0, step=0.5,
                                    description="No new player is born within this many ° of a camera's field edge")
    link_angle: Field[float] = Field(8.0, min=0.0, max=40.0, step=0.5,
                                     description="Two cameras' observations within this many ° of azimuth are one player")
    link_height: Field[float] = Field(0.15, min=0.0, max=1.0, step=0.01,
                                      description="Maximum fraction the two measured heights may differ when linking")
    hysteresis: Field[float] = Field(0.9, min=0.1, max=1.0, step=0.05,
                                     description="Edge-distance ratio another camera must beat to take over; lower is stickier")
    hold: Field[float] = Field(0.5, min=0.0, max=2.0, step=0.05,
                               description="Wait after a primary's replacement before the better camera takes it back (s)")


class RigSettings(BaseSettings):
    """The installation in metres, each length a radius from the fixture axis: where the lenses are
    (``camera_``) and where players are tracked (``zone_``), measured and taped; and the read-only
    numbers the tracker derives and tracks with (TRACKER.md, *The azimuth*)."""
    camera_radius: Field[float] = Field(0.0, min=0.0, max=1.0, step=0.01,
                                        description="Distance (m) of each lens from the fixture axis; 0 = no parallax correction")
    camera_height: Field[float] = Field(0.5, min=0.1, max=3.0, step=0.01,
                                        description="Lens height above the floor (m), measured")
    zone_min_radius: Field[float] = Field(1.5, min=0.25, max=10.0, step=0.05, newline=True,
                                          description="Radius (m) of the tracked floor's near edge — the nearest distance claimed")
    zone_max_radius: Field[float] = Field(3.5, min=0.5, max=15.0, step=0.05,
                                          description="Radius (m) of its far edge: the overlap band and the zone_filter limit")
    parallax_radius: Field[float] = Field(2.1, access=Field.READ,
                                          description="Radius (m) the world azimuth is corrected at — derived, the zone's harmonic mean")
    overlap: Field[float] = Field(0.0, access=Field.READ,
                                  description="Azimuth (°) two neighbours share, at the zone's far edge")
    # The delivered frame's shape; the two angles are the row model (`projection.row_model`).
    hfov: Field[float] = Field(127.0, access=Field.READ, newline=True,
                               description="Azimuth span (°) of the delivered frame, left edge to right")
    vfov: Field[float] = Field(79.5, access=Field.READ,
                              description="Angle span (°) of the delivered frame, bottom row to top row")
    view_tilt: Field[float] = Field(0.0, access=Field.READ,
                                    description="Where the straight image looks (°), as the frame was built with")
    angle_bottom: Field[float] = Field(-39.7, access=Field.READ,
                                       description="Angle (°) from eye level of the frame's bottom row; negative is below")
    angle_top: Field[float] = Field(39.7, access=Field.READ,
                                    description="Angle (°) from eye level of the frame's top row")
    # Where the sensor's picture reaches (TRACKER.md, *The tracker's distance*).
    feet_from: Field[float] = Field(0.0, access=Field.READ, newline=True,
                                    description="Nearest radius (m) with the feet in frame")
    hands_from: Field[float] = Field(0.0, access=Field.READ,
                                     description="Nearest radius (m) with 2.2 m raised hands in frame, on a camera's axis")
    hands_seam: Field[float] = Field(0.0, access=Field.READ,
                                     description="Nearest radius (m) with 2.2 m raised hands in frame, on a seam")


class PanoramicTrackerSettings(BaseSettings):
    fov: Field[float] = Field(110.0, access=Field.INIT, description="Azimuth span (°) of a camera's delivered frame, shared")
    # The frame geometry, shared from the camera group: what the warp was built with.
    resolution: Field[CameraResolution] = Field(CameraResolution.P800, access=Field.INIT,
                                                description="Sensor mode, shared — the frame's shape")
    view_tilt: Field[float] = Field(0.0, access=Field.INIT, description="Where the straight image looks (°), shared")
    lens_fov: Field[float] = Field(0.0, access=Field.INIT, description="Lens field (°) across the sensor width, shared; 0 = fov")
    lens_center_x: Field[float] = Field(0.0, access=Field.INIT, description="Optical center offset (px), shared")
    lens_center_y: Field[float] = Field(0.0, access=Field.INIT, description="Optical center offset (px), shared")
    # The intake's filters
    age_filter: Field[int] = Field(3, min=0, max=9, step=1,
                                   description="Minimum device track age (frames) before a detection counts")
    height_filter: Field[float] = Field(0.25, min=0.0, max=1.0, step=0.05,
                                        description="Minimum box height (fraction of frame) before a detection counts")
    zone_filter: Field[bool] = Field(True, widget=Widget.switch,
                                     description="Ignore players past rig.zone_max_radius")
    foot_offset: Field[float] = Field(0.0, min=0.0, max=0.2, step=0.005,
                                      description="How far below the feet the detector's box bottom sits (frame heights)")
    reacquire_angle: Field[float] = Field(5.0, min=0.0, max=20.0, step=0.5,
                                          description="How far (°) a re-acquired player may be from the lost one and still be them")
    same_cam_angle: Field[float] = Field(5.0, min=0.0, max=20.0, step=0.5,
                                         description="Gap (°) at which two tracks in one camera are still one player")
    lost_timeout: Field[float] = Field(2.0, min=1.0, max=5.0, step=0.1,
                                       description="Seconds a lost player is remembered, for seam links and re-acquisition")
    # Live read-outs, written by the tracker each tick (`PlayerSlots`).
    players: Field[int] = Field(0, access=Field.READ, newline=True,
                                description="Players holding a player slot, of max players")
    waiting: Field[int] = Field(0, access=Field.READ,
                                description="Players tracked but waiting for a free player slot")
    seam: Group[SeamSettings] = Group(SeamSettings)
    rig: Group[RigSettings] = Group(RigSettings)
