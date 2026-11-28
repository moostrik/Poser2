"""Pose smoothing filters using OneEuroFilter for noise reduction.

Provides smoothing for angles, points, and deltas with proper handling
of circular values and coordinate clamping.
"""

# Third-party imports
import numpy as np

# Pose imports
from .._utils.array_class import array_class
from .._utils.array_euro_smooth import EuroSmooth, AngleEuroSmooth, PointEuroSmooth
from ...features import BaseFeature
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field, Widget


class EuroSmootherSettings(BaseSettings):
    """Configuration for the One Euro smoother: two low-pass filters and one rule (POSE.md, *One Euro*, has
    the rule and how to tune it)."""
    min_cutoff:  Field[float] = Field(1.0,   min=0.001, max=10.0,  widget=Widget.log_slider, description="Minimum low-pass cutoff (Hz). Lower = more smooth, more lag")
    cutoff_rise: Field[float] = Field(0.025, min=0.001, max=100.0, widget=Widget.log_slider, description="Cutoff rise per raw-smoothed difference per second (Hz); lower = smoother")
    d_cutoff:    Field[float] = Field(1.0,   min=0.1,   max=10.0,  visible=False,            description="Low-pass on the raw-smoothed difference (Hz); lower = smoother when still")


class EuroSmoother(FilterNode):
    """Pose feature smoother using OneEuroFilter."""

    def __init__(self, settings: EuroSmootherSettings, feature_type: type[BaseFeature]) -> None:
        self.settings: EuroSmootherSettings = settings
        self._feature_type: type[BaseFeature] = feature_type
        smoother_cls = array_class(feature_type, EuroSmooth, AngleEuroSmooth, PointEuroSmooth)
        self._smoother = smoother_cls(
            vector_size=feature_type.length(),
            min_cutoff=settings.min_cutoff,
            cutoff_rise=settings.cutoff_rise,
            d_cutoff=settings.d_cutoff,
            clamp_range=feature_type.range()
        )

    def process(self, pose: Frame) -> Frame:
        feature_data = pose[self._feature_type]
        self._smoother.min_cutoff = self.settings.min_cutoff
        self._smoother.cutoff_rise = self.settings.cutoff_rise
        self._smoother.d_cutoff = self.settings.d_cutoff
        self._smoother.add_sample(feature_data.values, pose.timestamp)
        smoothed_values: np.ndarray = self._smoother.value
        smoothed_data = type(feature_data)(values=smoothed_values, scores=feature_data.scores)
        return replace(pose, {self._feature_type: smoothed_data})

    def reset(self) -> None:
        self._smoother.reset()
