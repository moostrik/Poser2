"""Deep Flow's pose pipeline: the stages, their steps and their clock domains.

The frame domain (the inference stage's poses, one push per image) runs the RAW, CLEAN and SMOOTH stages on the
pose pipeline's thread; the render tick drives LERP, where the points are shown where their estimated state puts
them at the tick's time.
"""

from __future__ import annotations

from modules.pose import nodes, pipeline, AngleMotion, AngleVelocity, Angles, BBox, Points2D

from ..settings import PoseGroup, Stage


def pipeline_spec(ps: PoseGroup, inference: pipeline.FrameSource) -> pipeline.PipelineSpec:
    """The pipeline on the app's pose settings ``ps``; ``inference`` is the inference stage its poses come from."""
    return pipeline.PipelineSpec([
        pipeline.StageSpec(Stage.RAW, inference, [], window=ps.window_raw),

        pipeline.StageSpec(Stage.CLEAN, Stage.RAW, [
            pipeline.PoseStep(nodes.DualConfidenceFilter, ps.point.confidence_filter, Points2D),
            pipeline.PoseStep(nodes.AngleExtractor, ps.angle_extractor),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
        ], window=ps.window_clean),

        pipeline.StageSpec(Stage.SMOOTH, Stage.CLEAN, [
            # The points are estimated once, in the image; the angles and their velocities are read from that
            # estimate (the velocity by the chain rule, with no difference between frames) and not smoothed again.
            pipeline.PoseStep(nodes.PointEstimator, ps.point.estimator),
            pipeline.PoseStep(nodes.AngleExtractor, ps.angle_extractor),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityFromPointsExtractor, ps.angle_extractor),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.motion.moving_average, AngleMotion),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
        ], window=ps.window_smooth),

        # The tick: the box crosses by its fit, the points by dead reckoning from their state in the image. The
        # tick's points are set in the tick's box, and the angles and their velocities are read from them once.
        pipeline.StageSpec(Stage.LERP, Stage.SMOOTH, [
            pipeline.PoseStep(nodes.PointsFromImagePointsExtractor),
            pipeline.PoseStep(nodes.AngleExtractor, ps.angle_extractor),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.StickyFiller, ps.angle.sticky, Angles),
            pipeline.PoseStep(nodes.AngleVelocityFromPointsExtractor, ps.angle_extractor),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            pipeline.PoseStep(nodes.StickyFiller, ps.velocity.sticky, AngleVelocity),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.motion.moving_average, AngleMotion),
            pipeline.GroupStep(nodes.MotionGateExtractor()),
        ], domain=pipeline.Domain.OUTPUT, interpolators=[
            pipeline.PoseStep(nodes.PredictInterpolator, ps.bbox.interpolator, BBox),
            pipeline.PoseStep(nodes.DeadReckoningInterpolator, ps.point.interpolator),
        ], window=ps.window_lerp),
    ])
