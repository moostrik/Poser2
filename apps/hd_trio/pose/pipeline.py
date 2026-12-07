"""HD Trio's pose pipeline: the stages, their steps and their clock domains.

The frame domain (the perception stage's poses, one push per image set) runs the RAW, CLEAN and SMOOTH stages on the
pose pipeline's thread; the render tick drives LERP, where the points are shown where their estimated state puts them
at the tick's time. The threaded analytics (window similarity and correlation) read the SMOOTH window and return
through the similarity hold, a group step of SMOOTH.
"""

from __future__ import annotations

from modules.pose import nodes, pipeline, AngleMotion, Points2D, Similarity

from ..settings import PoseGroup, Stage


def pipeline_spec(ps: PoseGroup, perception: pipeline.FrameSource, aspect_ratio: float,
                  similarity_hold: nodes.SimilarityResultHold) -> pipeline.PipelineSpec:
    """The pipeline on the app's pose settings ``ps``; ``perception`` is the perception stage its poses come from,
    ``aspect_ratio`` the width over the height of the box their points are in (the pose model's input) and
    ``similarity_hold`` the step the threaded analytics write their result to."""
    return pipeline.PipelineSpec([
        pipeline.StageSpec(Stage.RAW, perception, [], window=ps.raw.window),

        pipeline.StageSpec(Stage.CLEAN, Stage.RAW, [
            pipeline.PoseStep(nodes.DualConfidenceFilter, ps.clean.confidence_filter, Points2D),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityExtractor, ps.clean.velocity_extractor),
        ], window=ps.clean.window),

        pipeline.StageSpec(Stage.SMOOTH, Stage.CLEAN, [
            # The points are estimated once, in the image; the angles and their velocities are read from that
            # estimate (the velocity by the chain rule, with no difference between frames) and not smoothed again.
            pipeline.PoseStep(nodes.PointEstimator, ps.smooth.point_estimator),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityFromPointsExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.smooth.motion_extractor),
            pipeline.PoseStep(nodes.MovingAverageSmoother, ps.smooth.moving_average, AngleMotion),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            # The group steps: the latest result of the threaded analytics is held and stamped as Similarity and
            # LeaderScore; where presence is known, the sticky filler bridges a present pair's gap (a departed
            # player's slot stays NaN).
            pipeline.GroupStep(similarity_hold),
            pipeline.GroupStep(nodes.SimilarityStickyFiller(ps.smooth.similarity_sticky)),
        ], window=ps.smooth.window),

        # The tick: the points cross by dead reckoning from their state in the image, the box as the newest pose
        # has it, the newest pose's Similarity and LeaderScore with it. The tick's points are set in that box, and the
        # angles and their velocities are read from them once. A joint the estimator has lost is missing here too:
        # nothing is held. The motion level is worked out from the tick's velocities and eased by a spring follower;
        # the similarity, as the newest pose has it, is eased by its own.
        pipeline.StageSpec(Stage.LERP, Stage.SMOOTH, [
            pipeline.PoseStep(nodes.PointsFromImagePointsExtractor),
            pipeline.PoseStep(nodes.AngleExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleCalibrator),
            pipeline.PoseStep(nodes.AngleVelocityFromPointsExtractor, aspect_ratio),
            pipeline.PoseStep(nodes.AngleSymmetryExtractor),
            pipeline.PoseStep(nodes.MotionTimeExtractor),
            pipeline.PoseStep(nodes.AgeExtractor),
            pipeline.PoseStep(nodes.AngleMotionExtractor, ps.smooth.motion_extractor),
            pipeline.PoseStep(nodes.SpringFollower, ps.lerp.spring_follower, AngleMotion),
            pipeline.PoseStep(nodes.SpringFollower, ps.lerp.similarity_follower, Similarity),
            pipeline.GroupStep(nodes.MotionGateExtractor()),
        ], domain=pipeline.Domain.OUTPUT, interpolators=[
            pipeline.PoseStep(nodes.DeadReckoningInterpolator, ps.lerp.interpolator),
        ], window=ps.lerp.window),
    ])
