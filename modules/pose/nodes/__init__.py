"""Pose filter modules for processing and enriching pose data."""

from .nodes import                              NodeBase, FilterNode, GroupNode, InterpolatorNode

from .extractors.angle_extractor import         AngleExtractor, AngleExtractorSettings
from .extractors.angle_velocity_extractor import AngleVelocityExtractor, AngleVelocityExtractorSettings
from .extractors.angle_velocity_from_points_extractor import AngleVelocityFromPointsExtractor
from .extractors.points_from_image_points_extractor import PointsFromImagePointsExtractor
from .extractors.angle_motion_extractor import  AngleMotionExtractor, AngleMotionExtractorSettings
from .extractors.angle_symmetry_extractor import AngleSymmetryExtractor
from .extractors.age_extractor import           AgeExtractor
from .extractors.motion_time_extractor import   MotionTimeExtractor
from .extractors.leg_deviation_extractor import LegDeviationExtractor, LegDeviationExtractorSettings
from .extractors.arm_deviation_extractor import ArmDeviationExtractor, ArmDeviationExtractorSettings
from .extractors.arm_travel_extractor import    ArmTravelExtractor, ArmTravelExtractorSettings
from .extractors.shoulder_difference_extractor import ShoulderDifferenceExtractor
from .extractors.torso_tilt_extractor import    TorsoTiltExtractor, TorsoTiltExtractorSettings
from .extractors.azimuth_extractor import       AzimuthExtractor

from .group.posture_similarity_extractor import PostureSimilarityExtractor
from .group.similarity_sticky_filler import     SimilarityStickyFiller, SimilarityStickyFillerSettings
from .group.motion_gate_extractor import        MotionGateExtractor
from .group.similarity_result_hold import       SimilarityResultHold
from .group.group_sync_gate import              GroupSyncGate, GroupSyncSettings

from .filters.angle_calibrator import           AngleCalibrator, AngleCalibratorSettings
from .filters.confidence_filters import         ConfidenceFilterSettings,     ConfidenceFilter
from .filters.dual_confidence_filters import    DualConfidenceFilterSettings, DualConfidenceFilter
from .filters.predictors import                 PredictorSettings,    PredictionMethod,   Predictor
from .filters.ema_smoothers import              EmaSmootherSettings,  EmaSmoother
from .filters.euro_smoothers import             EuroSmootherSettings, EuroSmoother
from .filters.point_estimator import            PointEstimatorSettings, PointEstimator, Adaptation
from .filters.moving_average_smoothers import   MovingAverageSmootherSettings, WindowType, MovingAverageSmoother
from .filters.spring_followers import           SpringFollowerSettings, SpringFollower
from .filters.sticky_fillers import            StickyFillerSettings, StickyFiller
from .filters.rate_limiters import              RateLimiterSettings,  RateLimiter
from .filters.easing_node import                EasingNodeSettings,   EasingNode
from .filters.temporal_stabilizers import       TemporalStabilizerSettings,   TemporalStabilizer

from .interpolators.base_interpolator import    TickStep
from .interpolators.chase_interpolators import  ChaseInterpolatorSettings,    ChaseInterpolator
from .interpolators.lerp_interpolators import   LerpInterpolatorSettings,     LerpInterpolator
from .interpolators.predict_interpolators import PredictInterpolatorSettings, BlendMode, PredictInterpolator
from .interpolators.dead_reckoning_interpolator import DeadReckoningInterpolatorSettings, DeadReckoningInterpolator

from ..frame import                             FeatureWindow
