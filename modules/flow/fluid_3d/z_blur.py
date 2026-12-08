"""ZBlur: the z blur an injection takes (`shaders/z_blur.glsl`), and where the box sits in the world."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ZBlur:
    """The z blur: `sigma` its gaussian's sigma in true L at the body, `box_depth` the box's depth in L; the box
    maps the depth range `near` to `far` (m) onto its depth, and `view_span` is the meters one L spans per meter of
    depth. A `view_span` of 0 takes a true L as the box's."""
    sigma: float
    box_depth: float
    view_span: float = 0.0
    near: float = 0.0
    far: float = 0.0

    def z_scale(self, z_position: float) -> float:
        """The box's L per true L at `z_position` (0 front, 1 back): depth_ratio × view_span × d / (far − near), d
        the depth there; 1 without a view span."""
        depth_range: float = self.far - self.near
        if self.view_span <= 0.0 or depth_range <= 0.0:
            return 1.0
        return self.box_depth * self.view_span * (self.near + z_position * depth_range) / depth_range

    def sigma_share(self, z_position: float) -> float:
        """The sigma at `z_position`, a share of the box's depth."""
        return self.sigma * self.z_scale(z_position) / max(self.box_depth, 1e-6)

    @property
    def uniform(self) -> tuple[float, float, float, float]:
        """`uDepthRange`: the view's span, near, far and the box's depth."""
        return (self.view_span, self.near, self.far, self.box_depth)
