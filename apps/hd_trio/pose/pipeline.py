"""HD Trio's pose pipeline: the stages, their steps and their clock domains.

The frame domain (the perception stage's poses, one push per image set) runs the RAW, CLEAN, SMOOTH and PREDICT
stages on the pose pipeline's thread; the render tick drives LERP. The threaded analytics (window similarity and
correlation) read the SMOOTH window and return through the similarity hold, a group step of SMOOTH.
"""

from __future__ import annotations

from modules.pose import nodes, pipeline, AngleMotion, AngleVelocity, Angles, BBox, Points2D, Similarity

from ..settings import PoseGroup, Stage


def pipeline_spec(ps: PoseGroup, perception: pipeline.FrameSource, aspect_ratio: float,
                  similarity_hold: nodes.SimilarityResultHold) -> pipeline.PipelineSpec:
    """The pipeline on the app's pose settings ``ps``; ``perception`` is the perception stage its poses come from,
    ``aspect_ratio`` the width over the height of the box their points are in (the pose model's input) and
    ``similarity_hold`` the step the threaded analytics write their result to."""
    return pipeline.PipelineSpec([
        pipeline.StageSpec(Stage.RAW, perception, [], window=ps.window_raw),

        pipeline.StageSpec(Stage.CLEAN, Stage.RAW, [
            pipeline.PoseStep(nodes.DualConfidenceFilter, ps.point.confidence_filter, Points2D),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
        ], window=ps.window_clean),

        pipeline.StageSpec(Stage.SMOOTH, Stage.CLEAN, [
            pipeline.PoseStep(nodes.EuroSmoother, ps.point.smoother, Points2D),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityExtractor, ps.velocity.extractor),
            pipeline.PoseStep(nodes.EuroSmoother, ps.velocity.smoother, AngleVelocity),
            pipeline.PoseStep(nodes.EuroSmoother, ps.angle.smoother, Angles),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.motion.moving_average, AngleMotion),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            # The group steps: the latest result of the threaded analytics is held and stamped as Similarity and
            # LeaderScore; where presence is known, the sticky filler bridges a present pair's gap (a departed
            # player's slot stays NaN). Then the rows are smoothed.
            pipeline.GroupStep(similarity_hold),
            pipeline.GroupStep(nodes.SimilarityStickyFiller(ps.similarity.sticky)),
            pipeline.PoseStep(nodes.EuroSmoother, ps.similarity.smoother, Similarity),
        ], window=ps.window_smooth),

        pipeline.StageSpec(Stage.PREDICT, Stage.SMOOTH, [
            pipeline.PoseStep(nodes.Predictor, ps.point.prediction, Points2D),
            pipeline.PoseStep(nodes.Predictor, ps.angle.prediction, Angles),
            pipeline.PoseStep(nodes.Predictor, ps.velocity.prediction, AngleVelocity),
            pipeline.PoseStep(nodes.StickyFiller, ps.angle.sticky, Angles),
        ], window=ps.window_predict),

        pipeline.StageSpec(Stage.LERP, Stage.PREDICT, [
            pipeline.PoseStep(nodes.AngleSymmetryExtractor),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            pipeline.PoseStep(nodes.StickyFiller, ps.velocity.sticky, AngleVelocity),
            pipeline.PoseStep(nodes.EuroSmoother, ps.velocity.smoother, AngleVelocity),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.motion.extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.motion.moving_average, AngleMotion),
            pipeline.GroupStep(nodes.MotionGateExtractor()),
        ], domain=pipeline.Domain.OUTPUT, interpolators=[
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.bbox.interpolator, BBox),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.point.interpolator, Points2D),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.angle.interpolator, Angles),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.velocity.interpolator, AngleVelocity),
            pipeline.PoseStep(nodes.ChaseInterpolator, ps.similarity.interpolator, Similarity),
        ], window=ps.window_lerp),
    ])
