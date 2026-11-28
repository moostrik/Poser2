"""The spring follower: a feature that follows its values as a critically damped spring, stepped with the
frames' stamps (on a tick's stage, the tick's time)."""

from .._utils.array_class import array_class
from .._utils.array_spring_filter import AngleSpringFilter, PointSpringFilter, SpringFilter
from .._utils.feature_values import with_values
from ...features import BaseFeature
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class SpringFollowerSettings(BaseSettings):
    """Configuration for the spring follower."""
    follow_time: Field[float] = Field(100.0, min=0.0, max=5000.0, step=1.0, description="Time the value runs behind a steadily changing input (ms); 0 follows at once")


class SpringFollower(FilterNode):
    """Eases a feature's values with a spring filter (``_utils/array_spring_filter.py``): no overshoot, and the
    same result at any frame or tick rate. A missing value stays missing, and starts again at rest."""

    def __init__(self, settings: SpringFollowerSettings, feature_type: type[BaseFeature]) -> None:
        self.settings: SpringFollowerSettings = settings
        self._feature_type: type[BaseFeature] = feature_type
        filter_cls = array_class(feature_type, SpringFilter, AngleSpringFilter, PointSpringFilter)
        self._filter: SpringFilter = filter_cls(feature_type.length(), clamp_range=feature_type.range())

    def process(self, pose: Frame) -> Frame:
        feature_data = pose[self._feature_type]
        self._filter.follow_time = self.settings.follow_time / 1000.0
        followed = self._filter(feature_data.values.astype(float), pose.timestamp)
        return replace(pose, {self._feature_type: with_values(feature_data, followed.astype(feature_data.values.dtype))})

    def reset(self) -> None:
        self._filter.reset()
