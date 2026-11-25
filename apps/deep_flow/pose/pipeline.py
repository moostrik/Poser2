"""Deep Flow's pose pipeline: the stages, their steps and their clock domains.

The frame domain (the inference stage's poses, one push per image) runs the RAW, CLEAN and SMOOTH stages on the
pose pipeline's thread; the render tick drives LERP, where the predict interpolators show each feature where its fit
puts it at the tick's time.
"""

from __future__ import annotations

from modules.pose import nodes
from modules.pose.pipeline import Domain, FrameSource, GroupStep, PipelineSpec, PoseStep, StageSpec

from ..settings import PoseGroup, Stage


def pipeline_spec(ps: PoseGroup, inference: FrameSource) -> PipelineSpec:
    """The pipeline on the app's pose settings ``ps``; ``inference`` is the inference stage its poses come from."""
    return PipelineSpec([
        StageSpec(Stage.RAW, inference, [], window=ps.window_raw),

        StageSpec(Stage.CLEAN, Stage.RAW, [
            PoseStep(nodes.PointDualConfidenceFilter, ps.point.confidence_filter),
            PoseStep(nodes.AngleExtractor, ps.angle_extractor),
            PoseStep(nodes.AngleCalibrator),
            PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
        ], window=ps.window_clean),

        StageSpec(Stage.SMOOTH, Stage.CLEAN, [
            PoseStep(nodes.PointEuroSmoother, ps.point.smoother),
            PoseStep(nodes.AngleExtractor, ps.angle_extractor),
            PoseStep(nodes.AngleCalibrator),
            PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
            PoseStep(nodes.AngleVelocityEuroSmoother, ps.velocity.smoother),
            PoseStep(nodes.AngleEuroSmoother, ps.angle.smoother),
            PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            PoseStep(nodes.AngleMotionMovingAverageSmoother, ps.motion.moving_average),
            PoseStep(nodes.AngleSymmetryExtractor),
            PoseStep(nodes.MotionTimeExtractor),
            PoseStep(nodes.AgeExtractor),
            PoseStep(nodes.AngleStickyFiller, ps.angle.sticky),
        ], window=ps.window_smooth),

        StageSpec(Stage.LERP, Stage.SMOOTH, [
            PoseStep(nodes.AngleSymmetryExtractor),
            PoseStep(nodes.MotionTimeExtractor),
            PoseStep(nodes.AgeExtractor),
            PoseStep(nodes.AngleVelocityStickyFiller, ps.velocity.sticky),
            PoseStep(nodes.AngleVelocityEuroSmoother, ps.velocity.smoother),
            PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            PoseStep(nodes.AngleMotionMovingAverageSmoother, ps.motion.moving_average),
            GroupStep(nodes.MotionGateExtractor()),
        ], domain=Domain.OUTPUT, interpolators=[
            PoseStep(nodes.BBoxPredictInterpolator, ps.bbox.interpolator),
            PoseStep(nodes.PointPredictInterpolator, ps.point.interpolator),
            PoseStep(nodes.AnglePredictInterpolator, ps.angle.interpolator),
            PoseStep(nodes.AngleVelocityPredictInterpolator, ps.velocity.interpolator),
        ], window=ps.window_lerp),
    ])
