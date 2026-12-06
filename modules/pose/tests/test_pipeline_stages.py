"""End-to-end test of the pose stage chain, built by the pipeline builder from module nodes the way the apps'
pipeline files declare it (apps/hd_trio/pose/pipeline.py with White Space's azimuth and posture steps).

RAW → CLEAN → SMOOTH → PREDICT in the frame domain, then the crossing into LERP on the tick, driven tick by
tick with a moving skeleton for two tracks: a confidence dropout on one wrist, and one track that leaves and
comes back. App-local nodes (the playhead offset) are left out; similarity is fed into the result hold
instead of through the threaded WindowSimilarity. Keep the node lists in step with the apps' pipeline files
when their stages change.
"""

import logging
import math
import unittest
from enum import IntEnum
from functools import partial

import numpy as np

from modules.pose.analytics import SimilarityResult
from modules.pose.features import (
    FEATURES, Age, AngleLandmark, AngleMotion, Angles, AngleSymmetry, AngleVelocity, ArmDeviation, ArmTravel,
    Azimuth, BBox, BBoxAzimuth, LeaderScore, LegDeviation, MotionGate, MotionTime, PointLandmark, Points2D,
    ShoulderDifference, Similarity, TorsoTilt,
)
from modules.pose.frame import FrameDict, GroupRecord, replace
from modules.pose.nodes import (
    AgeExtractor, AngleCalibrator, AngleCalibratorSettings, AngleExtractor,
    AngleMotionExtractor, AngleMotionExtractorSettings, AngleSymmetryExtractor, AngleVelocityExtractor,
    AngleVelocityExtractorSettings, ArmDeviationExtractor, ArmDeviationExtractorSettings, ArmTravelExtractor,
    ArmTravelExtractorSettings, AzimuthExtractor, ChaseInterpolator, ChaseInterpolatorSettings,
    DualConfidenceFilter, DualConfidenceFilterSettings, EuroSmoother, EuroSmootherSettings,
    LegDeviationExtractor, LegDeviationExtractorSettings, MotionGateExtractor, MotionTimeExtractor,
    MovingAverageSmoother, MovingAverageSmootherSettings, Predictor, PredictorSettings,
    ShoulderDifferenceExtractor, SimilarityResultHold, SimilarityStickyFiller, SimilarityStickyFillerSettings,
    StickyFiller, StickyFillerSettings, TorsoTiltExtractor, TorsoTiltExtractorSettings,
)
from modules.pose.pipeline import Domain, GroupStep, PipelineSpec, PosePipeline, PosePipelineSettings, PoseStep, StageSpec
from modules.pose.window import WindowNodeSettings
from modules.utils import Rect

from ._builders import FPS, NUM_POSES, frame, points, skeleton_coords

TICKS = 90
DROPOUT = range(30, 35)        # track 0's left wrist falls below the confidence threshold
ABSENT = range(40, 50)         # track 1 is not detected
STAGES = ('raw', 'clean', 'smooth', 'predict', 'lerp')


class Stage(IntEnum):
    RAW = 0
    CLEAN = 1
    SMOOTH = 2
    PREDICT = 3
    LERP = 4


class _Source:
    """The camera source: pushes a tick's raw frames into the frame domain."""

    def __init__(self, track_ids: list[int]) -> None:
        self.track_ids = track_ids
        self._callbacks: list = []

    def add_frames_callback(self, callback) -> None:
        self._callbacks.append(callback)

    def emit(self, frames: FrameDict) -> None:
        for callback in self._callbacks:
            callback(frames)


class _Settings:
    """One settings object per role, shared across tracks as the app's settings tree does."""

    def __init__(self) -> None:
        self.confidence = DualConfidenceFilterSettings()
        self.point_sticky = StickyFillerSettings()
        self.aspect_ratio = 0.75           # the pose model's input, as the app hands it by constructor
        self.angle_calibrator = AngleCalibratorSettings()
        self.velocity_extractor = AngleVelocityExtractorSettings()
        self.point_smoother = EuroSmootherSettings()
        self.velocity_smoother = EuroSmootherSettings()
        self.angle_smoother = EuroSmootherSettings()
        self.azimuth_smoother = EuroSmootherSettings()
        self.motion_extractor = AngleMotionExtractorSettings()
        self.motion_average = MovingAverageSmootherSettings()
        self.leg_deviation = LegDeviationExtractorSettings()
        self.arm_deviation = ArmDeviationExtractorSettings()
        self.arm_travel = ArmTravelExtractorSettings()
        self.torso_tilt = TorsoTiltExtractorSettings()
        self.similarity_smoother = EuroSmootherSettings()
        self.point_prediction = PredictorSettings()
        self.angle_prediction = PredictorSettings()
        self.velocity_prediction = PredictorSettings()
        self.azimuth_prediction = PredictorSettings()
        self.angle_sticky = StickyFillerSettings()
        self.similarity_sticky = SimilarityStickyFillerSettings()
        self.velocity_sticky = StickyFillerSettings()
        self.point_interpolator = ChaseInterpolatorSettings()
        self.angle_interpolator = ChaseInterpolatorSettings()
        self.velocity_interpolator = ChaseInterpolatorSettings()
        self.similarity_interpolator = ChaseInterpolatorSettings()
        self.azimuth_interpolator = ChaseInterpolatorSettings()


class _Stages:
    def __init__(self) -> None:
        ps = self.settings = _Settings()
        self.source = _Source(list(range(NUM_POSES)))
        self.similarity_hold = SimilarityResultHold()
        self.pipeline = PosePipeline(PosePipelineSettings(), PipelineSpec([
            StageSpec(Stage.RAW, self.source, []),

            StageSpec(Stage.CLEAN, Stage.RAW, [
                PoseStep(DualConfidenceFilter, ps.confidence, Points2D),
                PoseStep(StickyFiller, ps.point_sticky, Points2D),
                PoseStep(AzimuthExtractor, lambda _cam, x: x),
                PoseStep(AngleExtractor, ps.aspect_ratio),
                PoseStep(AngleCalibrator, ps.angle_calibrator),
                PoseStep(AngleVelocityExtractor, ps.velocity_extractor),
            ]),

            StageSpec(Stage.SMOOTH, Stage.CLEAN, [
                PoseStep(EuroSmoother, ps.point_smoother, Points2D),
                PoseStep(AngleExtractor, ps.aspect_ratio),
                PoseStep(AngleCalibrator, ps.angle_calibrator),
                PoseStep(AngleVelocityExtractor, ps.velocity_extractor),
                PoseStep(EuroSmoother, ps.velocity_smoother, AngleVelocity),
                PoseStep(EuroSmoother, ps.angle_smoother, Angles),
                PoseStep(EuroSmoother, ps.azimuth_smoother, Azimuth),
                PoseStep(AngleMotionExtractor, ps.motion_extractor),
                PoseStep(MovingAverageSmoother, ps.motion_average, AngleMotion),
                PoseStep(AngleSymmetryExtractor, ps.leg_deviation),
                PoseStep(LegDeviationExtractor, ps.leg_deviation),
                PoseStep(ArmDeviationExtractor, ps.arm_deviation),
                PoseStep(ArmTravelExtractor, ps.arm_travel),
                PoseStep(ShoulderDifferenceExtractor),
                PoseStep(TorsoTiltExtractor, ps.torso_tilt, ps.aspect_ratio),
                PoseStep(MotionTimeExtractor),
                PoseStep(AgeExtractor),
                # The group steps: the held analytics result stamped, a present pair's gap bridged; then smoothed.
                GroupStep(self.similarity_hold),
                GroupStep(SimilarityStickyFiller(ps.similarity_sticky)),
                PoseStep(EuroSmoother, ps.similarity_smoother, Similarity),
            ], window=WindowNodeSettings()),

            StageSpec(Stage.PREDICT, Stage.SMOOTH, [
                PoseStep(Predictor, ps.point_prediction, Points2D),
                PoseStep(Predictor, ps.angle_prediction, Angles),
                PoseStep(Predictor, ps.velocity_prediction, AngleVelocity),
                PoseStep(Predictor, ps.azimuth_prediction, Azimuth),
                PoseStep(StickyFiller, ps.angle_sticky, Angles),
            ]),

            StageSpec(Stage.LERP, Stage.PREDICT, [
                PoseStep(AngleSymmetryExtractor, ps.leg_deviation),
                PoseStep(LegDeviationExtractor, ps.leg_deviation),
                PoseStep(ArmDeviationExtractor, ps.arm_deviation),
                PoseStep(ArmTravelExtractor, ps.arm_travel),
                PoseStep(ShoulderDifferenceExtractor),
                PoseStep(TorsoTiltExtractor, ps.torso_tilt, ps.aspect_ratio),
                PoseStep(MotionTimeExtractor),
                PoseStep(AgeExtractor),
                PoseStep(StickyFiller, ps.velocity_sticky, AngleVelocity),
                PoseStep(EuroSmoother, ps.velocity_smoother, AngleVelocity),
                PoseStep(AngleMotionExtractor, ps.motion_extractor),
                PoseStep(MovingAverageSmoother, ps.motion_average, AngleMotion),
                GroupStep(MotionGateExtractor()),
            ], domain=Domain.OUTPUT, interpolators=[
                PoseStep(ChaseInterpolator, ps.point_interpolator, Points2D),
                PoseStep(ChaseInterpolator, ps.angle_interpolator, Angles),
                PoseStep(ChaseInterpolator, ps.velocity_interpolator, AngleVelocity),
                PoseStep(ChaseInterpolator, ps.similarity_interpolator, Similarity),
                PoseStep(ChaseInterpolator, ps.azimuth_interpolator, Azimuth),
            ]),
        ]))
        self.out: dict[str, list[FrameDict]] = {}
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self._record, stage.name.lower()))

    def _record(self, name: str, frames: FrameDict) -> None:
        self.out[name].append(frames)

    def tick(self, raw: FrameDict, now: float) -> dict[str, list[FrameDict]]:
        """One input tick: the 30 Hz stages once on the bang, then two 60 Hz ticks of the output domain."""
        self.out = {name: [] for name in STAGES}
        self._feed_similarity(raw)
        self.source.emit(raw)
        assert self.pipeline.settle()           # the frame domain runs on its own thread
        for _ in range(2):
            self.pipeline.update(Domain.OUTPUT, now)
        return self.out

    def _feed_similarity(self, raw: FrameDict) -> None:
        """What WindowSimilarity publishes: nothing for fewer than two tracks, else a row per track."""
        similarity, leader = {}, {}
        for tid in (raw if len(raw) >= 2 else ()):
            values = np.full(NUM_POSES, np.nan, dtype=np.float32)
            scores = np.zeros(NUM_POSES, dtype=np.float32)
            lead = np.zeros(NUM_POSES, dtype=np.float32)
            for other in raw:
                if other != tid:
                    values[other], scores[other] = 0.6, 1.0
            similarity[tid] = Similarity(values, scores)
            leader[tid] = LeaderScore(lead, scores.copy())
        self.similarity_hold.set(SimilarityResult(similarity, leader))


def _raw(tick: int) -> FrameDict:
    t = tick / FPS
    frames: FrameDict = {}
    for tid in (0, 1):
        if tid == 1 and tick in ABSENT:
            continue
        swing = 0.8 * math.sin(2 * math.pi * 0.5 * t + tid)
        coords = skeleton_coords(left_elbow=swing, right_knee=0.3 * swing)
        scores = {PointLandmark.left_wrist: 0.1} if tid == 0 and tick in DROPOUT else None
        frames[tid] = frame(track_id=tid, cam_id=tid, t=t, features={
            Points2D: points(coords, scores),
            BBox: BBox.from_rect(Rect(0.2 + 0.3 * tid, 0.1, 0.25, 0.8)),
            BBoxAzimuth: BBoxAzimuth.from_value(0.5 + tid),
        })
    return frames


class PipelineStagesTest(unittest.TestCase):
    history: list[dict[str, list[FrameDict]]]
    errors: list[logging.LogRecord]

    @classmethod
    def setUpClass(cls) -> None:
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collect(level=logging.ERROR)
        logger = logging.getLogger('modules.pose')
        logger.addHandler(handler)
        try:
            stages = _Stages()
            stages.pipeline.start()
            try:
                cls.history = [stages.tick(_raw(i), i / FPS) for i in range(TICKS)]
            finally:
                stages.pipeline.stop()
        finally:
            logger.removeHandler(handler)
        cls.errors = records

    def _frames(self, stage: str):
        for tick, outputs in enumerate(self.history):
            for frames in outputs[stage]:
                for tid, f in frames.items():
                    yield tick, tid, f

    def test_no_errors_logged(self) -> None:
        self.assertEqual([r.getMessage() for r in self.errors], [])

    def test_every_stage_emits_once_per_bang_and_lerp_once_per_tick(self) -> None:
        for outputs in self.history:
            for stage in STAGES:
                self.assertEqual(len(outputs[stage]), 2 if stage == 'lerp' else 1, stage)

    def test_every_stage_emits_contract_valid_features(self) -> None:
        for stage in STAGES:
            with self.subTest(stage=stage):
                for tick, tid, f in self._frames(stage):
                    for ft in FEATURES:
                        if ft in f:
                            ok, err = f[ft].validate()
                            self.assertTrue(ok, f"tick {tick} track {tid} {ft.__name__}: {err}")

    def test_identity_is_preserved(self) -> None:
        for stage in STAGES:
            with self.subTest(stage=stage):
                for tick, tid, f in self._frames(stage):
                    self.assertEqual(f.track_id, tid)
                    self.assertEqual(f.cam_id, tid)
                    self.assertAlmostEqual(f.timestamp, tick / FPS, places=9)

    def test_every_present_track_comes_out_of_every_stage(self) -> None:
        for tick, outputs in enumerate(self.history):
            present = set(outputs['raw'][0])
            for stage in STAGES:
                for frames in outputs[stage]:
                    self.assertEqual(set(frames), present, f"tick {tick} stage {stage}")

    def test_smooth_stage_has_every_feature(self) -> None:
        expected = {Points2D, BBox, BBoxAzimuth, Azimuth, Angles, AngleVelocity, AngleMotion, AngleSymmetry, LegDeviation,
                    ArmDeviation, ArmTravel, ShoulderDifference, TorsoTilt, MotionTime, Age, Similarity, LeaderScore}
        _, _, f = list(self._frames('smooth'))[-1]
        self.assertEqual({ft for ft in FEATURES if ft in f}, expected)

    def test_azimuth_is_derived_at_clean_and_carried_to_lerp(self) -> None:
        # The skeleton's eyes sit on the box center and the test projection is the identity, so the eye
        # azimuth equals the bbox azimuth wherever it exists.
        for _, _, f in self._frames('raw'):
            self.assertNotIn(Azimuth, f)
        for stage in ('clean', 'smooth', 'predict', 'lerp'):
            with self.subTest(stage=stage):
                for tick, tid, f in self._frames(stage):
                    self.assertAlmostEqual(f[Azimuth].value, 0.5 + tid, places=4, msg=f"tick {tick} track {tid}")

    def test_lerp_stage_adds_the_motion_gate(self) -> None:
        _, _, f = list(self._frames('lerp'))[-1]
        self.assertIn(MotionGate, f)

    def test_sticky_fill_bridges_wrist_dropout(self) -> None:
        for tick in DROPOUT:
            clean = self.history[tick]['clean'][0][0]
            wrist = clean[Points2D]
            self.assertTrue(bool(wrist.valid_mask[PointLandmark.left_wrist]), tick)
            self.assertEqual(wrist.get_score(PointLandmark.left_wrist), 0.0)
            self.assertFalse(math.isnan(clean[Angles][AngleLandmark.left_elbow]), tick)

    def test_elbow_swing_survives_to_lerp(self) -> None:
        elbows = [f[Angles][AngleLandmark.left_elbow] for _, tid, f in self._frames('lerp') if tid == 0]
        self.assertTrue(all(not math.isnan(v) for v in elbows))
        self.assertGreater(max(elbows) - min(elbows), 1.0)

    def test_returning_track_starts_its_age_over(self) -> None:
        before = self.history[ABSENT.start - 1]['lerp'][-1][1][Age].value
        after = self.history[ABSENT.stop + 2]['lerp'][-1][1][Age].value
        self.assertGreater(before, 1.0)
        self.assertLess(after, 0.2)

    def test_similarity_to_a_departed_track_is_no_data(self) -> None:
        # With one track left, no similarity is published and nothing holds the last 0.6: the slot of the
        # departed track is NaN through PREDICT and LERP, not a value toward someone who is gone.
        before = self.history[ABSENT.start - 1]['predict'][0][0][Similarity][1]
        during = self.history[ABSENT.stop - 1]['predict'][0][0][Similarity][1]
        at_lerp = self.history[ABSENT.stop - 1]['lerp'][-1][0][Similarity][1]
        self.assertAlmostEqual(before, 0.6, places=2)
        self.assertTrue(math.isnan(during))
        self.assertTrue(math.isnan(at_lerp))


class FailedPushTest(unittest.TestCase):
    """A push whose steps fail runs through them again with its points NaN: every stage emits it once, and the next
    push as a push after a missing one."""

    def run_through(self, dropped: int | None, fail: bool) -> list[FrameDict]:
        """SMOOTH's poses of 20 pushes, push `dropped` failed after its steps have run (`fail`) or come missing."""
        stages = _Stages()
        out: list[FrameDict] = []
        stages.out = {name: [] for name in STAGES}
        stages.pipeline.add_frames_callback(Stage.SMOOTH, out.append)
        raw = stages.pipeline._stages[Stage.RAW]
        entry = raw.entry
        assert entry is not None
        stages.pipeline.start()
        try:
            for i in range(20):
                push: FrameDict = _raw(i)
                if i == dropped and not fail:
                    push = {tid: replace(f, {Points2D: Points2D.create_dummy()}) for tid, f in push.items()}
                if i == dropped and fail:
                    def failing(frames: FrameDict, group: GroupRecord) -> None:
                        raw.entry = entry
                        raise ValueError("fails")
                    raw.entry = failing
                    with self.assertLogs('modules.utils.stage', 'ERROR'):
                        stages.source.emit(push)
                        assert stages.pipeline.settle()
                else:
                    stages.source.emit(push)
                    assert stages.pipeline.settle()
        finally:
            stages.pipeline.stop()
        self.assertEqual(sum(thread.dropped for thread in stages.pipeline._threads), 1 if fail and dropped is not None else 0)
        return out

    def test_a_failed_push_is_as_a_missing_one(self) -> None:
        failed, missing = self.run_through(10, True), self.run_through(10, False)
        self.assertEqual(len(failed), 20)
        for a, b in zip(failed, missing):
            np.testing.assert_allclose(a[0][Points2D].values, b[0][Points2D].values, equal_nan=True)
            np.testing.assert_allclose(a[0][AngleVelocity].values, b[0][AngleVelocity].values, equal_nan=True)

    def test_steps_run_twice_on_one_push_leave_the_next_ones_finite(self) -> None:
        """A step that fails leaves the steps before it run: the same push, missing, runs them again."""
        stages = _Stages()
        out: list[FrameDict] = []
        stages.out = {name: [] for name in STAGES}
        stages.pipeline.add_frames_callback(Stage.CLEAN, out.append)
        clean = stages.pipeline._trackers[Stage.CLEAN][0]
        process = clean.process
        stages.pipeline.start()
        try:
            for i in range(20):
                if i == 10:
                    def twice(frames: FrameDict) -> FrameDict:
                        process(frames)
                        return process({tid: replace(f, {Points2D: Points2D.create_dummy()}) for tid, f in frames.items()})
                    clean.process = twice
                stages.source.emit(_raw(i))
                assert stages.pipeline.settle()
                clean.process = process
        finally:
            stages.pipeline.stop()
        self.assertEqual(len(out), 20)
        for frames in out[11:]:
            self.assertTrue(np.all(np.isfinite(frames[0][Angles].values[frames[0][Angles].scores > 0.0])))


if __name__ == "__main__":
    unittest.main()
