"""White Space's pose pipeline: the stages, their steps and their clock domains.

The frame domain (the perception stage's poses, one push per image set) runs the RAW, CLEAN, SMOOTH and PREDICT
stages on the pose pipeline's thread. The light tick drives LERP: the interpolated
players and the dummy meet there, and everything a person has is stamped on both, the hit included; the hit
streak and the group sync, the gate on the group's similarity, go to the LERP group record. ``docs/POSE_INSTRUMENT.md``
says what the stages mean to the consumers and ``docs/SIMILARITY.md`` what the similarity steps compute.
"""

from __future__ import annotations

from typing import Callable

from modules.pose import features, nodes, pipeline, AngleMotion, AngleVelocity, Angles, Azimuth, Distance, Points2D, Similarity

from ..light import LightSettings
from ..settings import PoseGroup, Stage
from .dummy import Dummy
from .hit import HitExtractor
from .hit_sync import HitSync
from .neutral_weight import NeutralWeight
from .playhead_offset import PlayheadOffset, PlayheadOffsetExtractor


def pipeline_spec(ps: PoseGroup, aspect_ratio: float, light: LightSettings, perception: pipeline.FrameSource, dummy: Dummy,
                  column_to_azimuth: Callable[[int, float], float], playhead_phase: Callable[[], float],
                  playhead_bars: Callable[[], float]) -> pipeline.PipelineSpec:
    """The pipeline on the app's pose settings ``ps``, with ``aspect_ratio`` the width over the height of the box the
    points are in (the pose model's input), and the light settings (the playhead's rate, for the hit);
    ``perception`` is the perception stage its poses come from, ``column_to_azimuth`` the
    tracker's geometry for the eye azimuth, ``playhead_phase`` and ``playhead_bars`` the board's playhead for the
    LERP stage's playhead offset and the hit sync's round."""
    return pipeline.PipelineSpec([
        pipeline.StageSpec(Stage.RAW, perception, [], window=ps.window_raw),

        pipeline.StageSpec(Stage.CLEAN, Stage.RAW, [
            pipeline.PoseStep(nodes.DualConfidenceFilter, ps.point.confidence, Points2D),
            pipeline.PoseStep(nodes.StickyFiller, ps.point.sticky, Points2D),
            # Here, not later: the keypoints are still normalised in the crop they came from, so the box's
            # jitter cancels out of the eye azimuth. A held eye moves with the box.
            pipeline.PoseStep(nodes.AzimuthExtractor, column_to_azimuth),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator, ps.angle_calibrator),
            pipeline.PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
        ], window=ps.window_clean),

        pipeline.StageSpec(Stage.SMOOTH, Stage.CLEAN, [
            pipeline.PoseStep(nodes.EuroSmoother, ps.point.smoother, Points2D),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator, ps.angle_calibrator),
            pipeline.PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
            pipeline.PoseStep(nodes.EuroSmoother, ps.velocity.smoother, AngleVelocity),
            pipeline.PoseStep(nodes.EuroSmoother, ps.angle.smoother, Angles),
            pipeline.PoseStep(nodes.EuroSmoother, ps.azimuth.smoother, Azimuth),
            pipeline.PoseStep(nodes.EuroSmoother, ps.distance.smoother, Distance),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.motion.moving_average, AngleMotion),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor, ps.leg_deviation_extractor),
            pipeline.PoseStep(nodes.LegDeviationExtractor, ps.leg_deviation_extractor),
            pipeline.PoseStep(nodes.ArmDeviationExtractor, ps.arm_deviation_extractor),
            pipeline.PoseStep(nodes.ArmTravelExtractor, ps.arm_travel_extractor),
            pipeline.PoseStep(nodes.ShoulderDifferenceExtractor),
            pipeline.PoseStep(nodes.TorsoTiltExtractor, ps.torso_tilt_extractor, aspect_ratio),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            # The group steps: the posture similarity (the pairwise distance of the poses as a 0..1 similarity)
            # stamped on them; where presence is known, the sticky filler bridges a present pair's gap (a departed
            # player's slot stays NaN); the neutral weight scales a pair by how far both are out of neutral (their
            # arm deviation, this frame's). Then the rows are smoothed.
            pipeline.GroupStep(nodes.PostureSimilarityExtractor(ps.similarity.posture)),
            pipeline.GroupStep(nodes.SimilarityStickyFiller(ps.similarity.sticky)),
            pipeline.GroupStep(NeutralWeight(ps.similarity.neutral_weight)),
            pipeline.PoseStep(nodes.EuroSmoother, ps.similarity.smoother, Similarity),
        ], window=ps.window_smooth),

        pipeline.StageSpec(Stage.PREDICT, Stage.SMOOTH, [
            pipeline.PoseStep(nodes.Predictor, ps.point.prediction, Points2D),
            pipeline.PoseStep(nodes.Predictor, ps.angle.prediction, Angles),
            pipeline.PoseStep(nodes.Predictor, ps.velocity.prediction, AngleVelocity),
            pipeline.PoseStep(nodes.Predictor, ps.azimuth.prediction, Azimuth),
            pipeline.PoseStep(nodes.StickyFiller, ps.angle.sticky, Angles),
        ], window=ps.window_predict),

        # The light tick: the players interpolated from PREDICT, the dummy polled, then the LERP filters stamp on
        # both everything a person has (the playhead offset, the symmetries, the leg deviation, the bend).
        pipeline.StageSpec(Stage.LERP, pipeline.Merge(Stage.PREDICT, dummy), [
            # First, before the extractors: every angle-derived measure (arm travel, leg deviation) inherits
            # the cap, and the sound's angle messages read the same values.
            pipeline.PoseStep(nodes.RateLimiter, ps.angle.rate_limiter, Angles),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor, ps.leg_deviation_extractor),
            pipeline.PoseStep(nodes.LegDeviationExtractor, ps.leg_deviation_extractor),
            pipeline.PoseStep(nodes.ArmDeviationExtractor, ps.arm_deviation_extractor),
            pipeline.PoseStep(nodes.ArmTravelExtractor, ps.arm_travel_extractor),
            pipeline.PoseStep(nodes.ShoulderDifferenceExtractor),
            pipeline.PoseStep(nodes.TorsoTiltExtractor, ps.torso_tilt_extractor, aspect_ratio),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            pipeline.PoseStep(nodes.StickyFiller, ps.velocity.sticky, AngleVelocity),
            pipeline.PoseStep(nodes.EuroSmoother, ps.velocity.smoother, AngleVelocity),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.motion.moving_average, AngleMotion),
            pipeline.PoseStep(PlayheadOffsetExtractor, playhead_phase),
            # The hit: the one crossing detector stamps Hit on the pose the playhead is closest to this tick, and
            # the hit sync records that pose and writes the streak to the LERP group record.
            pipeline.GroupStep(HitExtractor(light)),
            pipeline.GroupStep(HitSync(ps.hit_sync, ps.similarity.posture, ps.similarity.neutral_weight, playhead_bars)),
            pipeline.GroupStep(nodes.MotionGateExtractor()),
            # Last, on the interpolated similarity rows: the group's level and the gate on it (group sync), written
            # to the LERP group record; the instrument and the state machine read it off the board.
            pipeline.GroupStep(nodes.GroupSyncGate(ps.similarity.group_sync)),
        ], domain=pipeline.Domain.OUTPUT, interpolators=[
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.point.interpolator, Points2D),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.angle.interpolator, Angles),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.velocity.interpolator, AngleVelocity),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.similarity.interpolator, Similarity),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.azimuth.interpolator, Azimuth),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.distance.interpolator, Distance),
        # The LERP window also holds the app-local playhead offset (the only stage where it is stamped) so the
        # data layers can graph it.
        ], window=ps.window_lerp, window_features=features.SCALAR_FEATURES + [PlayheadOffset]),
    ])
