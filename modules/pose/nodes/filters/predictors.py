"""Pose prediction filters: a feature extrapolated ``lead`` seconds past its frame's stamp.

The fit (linear or quadratic) is on the last ``fit_frames`` frames and their stamps, so a dropped camera frame
leaves the velocity as it is; angles wrap and points clamp.
"""

# Third-party imports
import numpy as np

# Pose imports
from ...features import BaseFeature
from .._utils.array_class import array_class
from .._utils.array_predict import AnglePredict, PointPredict, Predict, PredictionMethod
from .._utils.feature_values import with_values
from ..nodes import FilterNode
from ...frame import Frame, replace
from modules.settings import BaseSettings, Field


class PredictorSettings(BaseSettings):
    """Configuration for pose prediction."""
    method:     Field[PredictionMethod] = Field(PredictionMethod.QUADRATIC, description="The fit: none, linear or quadratic")
    fit_frames: Field[int]   = Field(3, min=2, max=10, description="Frames the fit spans")
    lead:       Field[float] = Field(1.0 / 30.0, min=0.0, max=0.5, step=0.001, description="Seconds past the frame's stamp the pose is extrapolated to")


class Predictor(FilterNode):
    """Pose feature predictor."""

    def __init__(self, settings: PredictorSettings, feature_type: type[BaseFeature]) -> None:
        self.settings = settings
        self._feature_type = feature_type
        predictor_cls = array_class(feature_type, Predict, AnglePredict, PointPredict)
        self._predictor = predictor_cls(
            vector_size=feature_type.length(),
            method=settings.method,
            fit_frames=settings.fit_frames,
            clamp_range=feature_type.range()
        )

    def process(self, pose: Frame) -> Frame:
        """Add the frame's feature to the fit and return the pose with the feature ``lead`` seconds ahead."""
        feature_data = pose[self._feature_type]
        self._predictor.method = self.settings.method
        self._predictor.fit_frames = self.settings.fit_frames

        self._predictor.add_sample(feature_data.values, pose.timestamp)
        predicted_values: np.ndarray = self._predictor.at(pose.timestamp + self.settings.lead)

        return replace(pose, {self._feature_type: with_values(feature_data, predicted_values)})

    def reset(self) -> None:
        """Reset the predictor's internal state (clear sample history)."""
        self._predictor.reset()
