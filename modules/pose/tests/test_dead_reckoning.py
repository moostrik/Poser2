"""Tests for the points' crossing by dead reckoning: the state blend, the interpolator and the tick's box."""

import gc
import math
import unittest
import weakref

import numpy as np

from modules.pose.features import BBox, ImagePoints2D, ImagePointVelocity2D, PointLandmark, Points2D
from modules.pose.frame import Frame
from modules.pose.nodes import (
    BlendMode, DeadReckoningInterpolator, DeadReckoningInterpolatorSettings, PointEstimator, PointEstimatorSettings,
    PointsFromImagePointsExtractor, PredictInterpolator, PredictInterpolatorSettings, PredictionMethod, TickStep,
)
from modules.pose.nodes._utils.array_predict_blend import PointStateBlend
from modules.pose.trackers import InterpolatorPipeline
from modules.utils import Rect

from ._builders import frame

P = PointLandmark
N = len(PointLandmark)
FRAME = 0.04                # s between poses: 25 a second
BOX = Rect(0.2, 0.1, 0.3, 0.6)


def _blend(blend_mode: BlendMode = BlendMode.NONE, max_horizon: float = 0.065) -> PointStateBlend:
    return PointStateBlend(1, blend_mode, 0.0, max_horizon)


class PointStateBlendTest(unittest.TestCase):
    def test_carries_the_state_on_at_constant_speed(self) -> None:
        blend = _blend()
        blend.set_state(np.array([[0.5, 0.4]]), np.array([[1.0, -0.5]]), 10.0)
        np.testing.assert_allclose(blend.at(10.03), [[0.53, 0.385]])

    def test_the_cap_holds_the_point_and_never_drops_it(self) -> None:
        blend = _blend(max_horizon=0.065)
        blend.set_state(np.array([[0.5, 0.4]]), np.array([[1.0, 0.0]]), 10.0)
        for time in (10.065, 10.1, 11.0):
            np.testing.assert_allclose(blend.at(time), [[0.565, 0.4]])
        self.assertAlmostEqual(blend.horizon, 0.065)

    def test_a_new_frames_correction_is_eased_in(self) -> None:
        # The new state says the point is 0.01 further than the old one put it: on the first tick after the
        # frame the output is still what the old state showed, a frame later it is the new state's.
        blend = _blend(BlendMode.RAMP, max_horizon=0.2)
        blend.set_state(np.array([[0.5, 0.4]]), np.array([[1.0, 0.0]]), 10.0)
        blend.set_state(np.array([[0.55, 0.4]]), np.array([[1.0, 0.0]]), 10.0 + FRAME)
        first = blend.at(10.05)
        np.testing.assert_allclose(first, [[0.55, 0.4]])                 # the old state: 0.5 + 1.0 * 0.05
        later = blend.at(10.05 + FRAME)
        np.testing.assert_allclose(later, [[0.55 + 1.0 * 0.05, 0.4]])   # the new state alone
        between = blend.at(10.05 + FRAME / 2)
        self.assertTrue(first[0, 0] < between[0, 0] < later[0, 0])

    def test_a_point_missing_on_the_newest_frame_is_nan(self) -> None:
        blend = _blend(BlendMode.RAMP)
        blend.set_state(np.array([[0.5, 0.4]]), np.array([[1.0, 0.0]]), 10.0)
        blend.set_state(np.array([[np.nan, np.nan]]), np.array([[np.nan, np.nan]]), 10.0 + FRAME)
        self.assertTrue(np.all(np.isnan(blend.at(10.05))))
        blend.set_state(np.array([[0.6, 0.4]]), np.array([[0.0, 0.0]]), 10.0 + 2 * FRAME)
        np.testing.assert_allclose(blend.at(10.09), [[0.6, 0.4]])        # back, with nothing to ease from


def _pose(t: float, x: float, speed: float, box: Rect | None = BOX, present: bool = True, score: float = 0.8) -> Frame:
    """A pose whose nose is at ``x`` in the image, moving at ``speed`` (image sizes per second) along x."""
    values = np.full((N, 2), np.nan, dtype=np.float32)
    velocity = np.full((N, 2), np.nan, dtype=np.float32)
    scores = np.zeros(N, dtype=np.float32)
    if present:
        values[P.nose] = (x, 0.4)
        velocity[P.nose] = (speed, 0.0)
        scores[P.nose] = score
    features: dict = {ImagePoints2D: ImagePoints2D(values, scores), ImagePointVelocity2D: ImagePointVelocity2D(velocity, scores.copy())}
    if box is not None:
        features[BBox] = BBox.from_rect(box)
    return frame(t=t, features=features)


def _settings(**fields: float) -> DeadReckoningInterpolatorSettings:
    settings = DeadReckoningInterpolatorSettings()
    settings.step = TickStep.MEASURED               # the tick's time as passed
    settings.blend_mode = BlendMode.NONE
    for name, value in fields.items():
        setattr(settings, name, value)
    return settings


def _nose_x(pose: Frame | None) -> float:
    assert pose is not None
    return float(pose[ImagePoints2D][P.nose][0])


class DeadReckoningInterpolatorTest(unittest.TestCase):
    def test_update_before_set_is_none(self) -> None:
        self.assertIsNone(DeadReckoningInterpolator(_settings()).update(1.0))

    def test_shows_the_point_where_its_state_puts_it_at_the_tick(self) -> None:
        node = DeadReckoningInterpolator(_settings())
        node.set(_pose(10.0, 0.5, 1.0))
        out = node.update(10.03)
        assert out is not None
        self.assertAlmostEqual(_nose_x(out), 0.53, places=6)
        self.assertAlmostEqual(out[ImagePoints2D].get_score(P.nose), 0.8, places=6)
        np.testing.assert_allclose(out[ImagePointVelocity2D][P.nose], [1.0, 0.0])    # the state's velocity crosses as it is
        ok, err = out[ImagePoints2D].validate()
        self.assertTrue(ok, err)

    def test_pose_at_reads_the_points_at_any_time_without_the_delay(self) -> None:
        node = DeadReckoningInterpolator(_settings(output_delay=0.02))
        self.assertIsNone(node.pose_at(10.0))
        node.set(_pose(10.0, 0.5, 1.0))
        out = node.pose_at(9.99)                       # before the frame: its state carried back
        assert out is not None
        self.assertAlmostEqual(_nose_x(out), 0.49, places=6)
        self.assertEqual(out.timestamp, 9.99)
        self.assertAlmostEqual(out[ImagePoints2D].get_score(P.nose), 0.8, places=6)

    def test_pose_at_leaves_the_ticks_blend_as_it_is(self) -> None:
        settings = _settings(max_horizon=0.2)
        settings.blend_mode = BlendMode.RAMP
        read, ticked = DeadReckoningInterpolator(settings), DeadReckoningInterpolator(settings)
        for node in (read, ticked):
            node.set(_pose(10.0, 0.5, 1.0))
            node.update(10.02)
            node.set(_pose(10.0 + FRAME, 0.55, 1.0))
        read.pose_at(10.01)
        for now in (10.05, 10.05 + FRAME / 2, 10.05 + FRAME):
            self.assertAlmostEqual(_nose_x(read.update(now)), _nose_x(ticked.update(now)), places=6)

    def test_output_delay_aims_past_the_tick(self) -> None:
        node = DeadReckoningInterpolator(_settings(output_delay=0.02))
        node.set(_pose(10.0, 0.5, 1.0))
        self.assertAlmostEqual(_nose_x(node.update(10.03)), 0.55, places=6)

    def test_past_max_horizon_the_point_is_held_not_dropped(self) -> None:
        node = DeadReckoningInterpolator(_settings(max_horizon=0.065))
        node.set(_pose(10.0, 0.5, 1.0))
        for now in (10.065, 10.08, 10.5):
            out = node.update(now)
            self.assertAlmostEqual(_nose_x(out), 0.565, places=6)
            assert out is not None
            self.assertAlmostEqual(out[ImagePoints2D].get_score(P.nose), 0.8, places=6)

    def test_rest_speed_fades_the_prediction_out(self) -> None:
        # The speed is counted in box heights a second: the box is 0.6 of the image high, rest_speed 0.1, so
        # 0.06 image sizes a second is the rest speed and 0.12 twice it.
        for speed, carried in ((0.03, 0.0), (0.06, 0.0), (0.09, 0.5), (0.12, 1.0), (0.6, 1.0)):
            with self.subTest(speed=speed):
                node = DeadReckoningInterpolator(_settings(rest_speed=0.1))
                node.set(_pose(10.0, 0.5, speed))
                self.assertAlmostEqual(_nose_x(node.update(10.05)), 0.5 + carried * speed * 0.05, places=6)

    def test_rest_speed_zero_carries_every_point_on(self) -> None:
        node = DeadReckoningInterpolator(_settings(rest_speed=0.0))
        node.set(_pose(10.0, 0.5, 0.01))
        self.assertAlmostEqual(_nose_x(node.update(10.05)), 0.5005, places=6)

    def test_score_does_not_step_at_a_pose(self) -> None:
        # The score falls from 0.8 to 0.4 on a pose: the first tick after it still shows 0.8, a pose interval
        # later 0.4, and no tick between steps by more than the ramp's share.
        settings = _settings()
        settings.blend_mode = BlendMode.RAMP
        node = DeadReckoningInterpolator(settings)
        tick = FRAME / 4
        node.set(_pose(10.0 - FRAME, 0.5, 0.0))
        node.set(_pose(10.0, 0.5, 0.0))
        shown: list[float] = []
        for i in range(4):
            out = node.update(10.0 + i * tick)
            assert out is not None
            shown.append(out[ImagePoints2D].get_score(P.nose))
        self.assertTrue(all(abs(score - 0.8) < 1e-6 for score in shown))
        node.set(_pose(10.0 + FRAME, 0.5, 0.0, score=0.4))
        for i in range(4, 9):
            out = node.update(10.0 + i * tick)
            assert out is not None
            shown.append(out[ImagePoints2D].get_score(P.nose))
        self.assertAlmostEqual(shown[4], 0.8, places=6)                  # the first tick after the pose: no step
        self.assertAlmostEqual(shown[8], 0.4, places=6)                  # a pose interval later: the new score
        steps = np.abs(np.diff(shown))
        self.assertLessEqual(float(np.max(steps)), 0.4 / 4 + 1e-6)

    def test_a_point_carried_without_a_measurement_is_shown_with_its_score(self) -> None:
        # The estimator hands a point it predicts on as a state with a lower score: the tick shows it.
        node = DeadReckoningInterpolator(_settings())
        node.set(_pose(10.0, 0.5, 1.0))
        node.set(_pose(10.0 + FRAME, 0.54, 1.0, score=0.3))
        out = node.update(10.05)
        assert out is not None
        self.assertAlmostEqual(_nose_x(out), 0.55, places=6)
        self.assertAlmostEqual(out[ImagePoints2D].get_score(P.nose), 0.3, places=6)
        self.assertAlmostEqual(PointsFromImagePointsExtractor().process(out)[Points2D].get_score(P.nose), 0.3, places=6)

    def test_point_missing_on_the_newest_pose_is_nan_with_score_zero(self) -> None:
        node = DeadReckoningInterpolator(_settings())
        node.set(_pose(10.0, 0.5, 1.0))
        node.set(_pose(10.0 + FRAME, 0.54, 1.0, present=False))
        out = node.update(10.05)
        assert out is not None
        self.assertTrue(math.isnan(_nose_x(out)))
        self.assertEqual(out[ImagePoints2D].get_score(P.nose), 0.0)
        ok, err = out[ImagePoints2D].validate()
        self.assertTrue(ok, err)

    def test_settings_are_followed_live(self) -> None:
        settings = _settings(max_horizon=0.065)
        node = DeadReckoningInterpolator(settings)
        node.set(_pose(10.0, 0.5, 1.0))
        self.assertAlmostEqual(_nose_x(node.update(10.1)), 0.565, places=6)
        settings.max_horizon = 0.2
        self.assertAlmostEqual(_nose_x(node.update(10.1)), 0.6, places=6)

    def test_horizon_readout_is_written_about_once_a_second(self) -> None:
        settings = _settings(max_horizon=0.2)
        node = DeadReckoningInterpolator(settings)
        for i in range(60):                          # poses and ticks together, each tick 30 ms past its pose
            node.set(_pose(10.0 + i * FRAME, 0.5, 0.0))
            node.update(10.0 + i * FRAME + 0.03)
        self.assertAlmostEqual(settings.horizon, 30.0, places=3)

    def test_horizon_readout_is_the_distance_before_the_clamp(self) -> None:
        settings = _settings(max_horizon=0.065)
        node = DeadReckoningInterpolator(settings)
        for i in range(60):                          # each tick 90 ms past its pose: past the cap
            node.set(_pose(10.0 + i * FRAME, 0.5, 1.0))
            self.assertAlmostEqual(_nose_x(node.update(10.0 + i * FRAME + 0.09)), 0.565, places=6)
        self.assertAlmostEqual(settings.horizon, 90.0, places=3)

    def test_an_interpolator_does_not_follow_its_settings(self) -> None:
        # It reads them at each frame and tick and holds no callback on them, so nothing keeps it alive.
        settings = _settings()
        for build in (lambda: DeadReckoningInterpolator(settings), lambda: PredictInterpolator(PredictInterpolatorSettings(), BBox)):
            reference = weakref.ref(build())
            gc.collect()
            self.assertIsNone(reference())

    def test_reset_forgets_the_state(self) -> None:
        node = DeadReckoningInterpolator(_settings())
        node.set(_pose(10.0, 0.5, 1.0))
        node.reset()
        self.assertIsNone(node.update(10.03))


class TickBoxTest(unittest.TestCase):
    """A crossing with the box by its own interpolator and the points by dead reckoning: the tick's points are
    set in the tick's box."""

    def test_points_in_the_ticks_box_give_the_ticks_image_points_back(self) -> None:
        box_settings = PredictInterpolatorSettings()
        box_settings.step = TickStep.MEASURED
        box_settings.method = PredictionMethod.LINEAR
        box_settings.fit_frames = 2
        box_settings.blend_mode = BlendMode.NONE
        crossing = InterpolatorPipeline([PredictInterpolator(box_settings, BBox), DeadReckoningInterpolator(_settings())])
        extractor = PointsFromImagePointsExtractor()
        for i in range(3):                           # the box walks 0.5 image sizes a second, the nose 1.0
            box = Rect(0.2 + 0.5 * i * FRAME, 0.1, 0.3, 0.6)
            crossing.set(_pose(10.0 + i * FRAME, 0.5 + i * FRAME, 1.0, box=box))
        tick = crossing.update(10.0 + 2 * FRAME + 0.03)
        assert tick is not None
        out = extractor.process(tick)
        tick_box = out[BBox].to_rect()
        self.assertAlmostEqual(tick_box.x, 0.2 + 0.5 * (2 * FRAME + 0.03), places=5)             # the tick's box, not the frame's
        self.assertAlmostEqual(_nose_x(out), 0.5 + 2 * FRAME + 0.03, places=5)
        np.testing.assert_allclose(out[Points2D].to_image(tick_box)[P.nose], out[ImagePoints2D][P.nose], atol=1e-6)
        self.assertAlmostEqual(out[Points2D].get_score(P.nose), 0.8, places=6)

    def test_a_point_not_measured_is_nan_on_the_frame_and_carried_on_the_tick(self) -> None:
        # The estimator in front of the crossing: a nose measured for a second, then not. The frame's Points2D
        # is NaN at once; the tick's Points2D shows the nose, with a score that falls, until the estimator
        # loses it.
        estimator = PointEstimator(PointEstimatorSettings())
        crossing = InterpolatorPipeline([DeadReckoningInterpolator(_settings())])
        extractor = PointsFromImagePointsExtractor()

        def pose(i: int, measured: bool) -> Frame:
            values = np.full((N, 2), np.nan, dtype=np.float32)
            scores = np.zeros(N, dtype=np.float32)
            if measured:
                values[P.nose], scores[P.nose] = (0.5, 0.5), 1.0
            return frame(t=10.0 + i * FRAME, features={Points2D: Points2D(values, scores), BBox: BBox.from_rect(BOX)})

        for i in range(25):
            crossing.set(estimator.process(pose(i, True)))
        shown: list[float] = []
        for i in range(25, 25 + 500):
            estimated = estimator.process(pose(i, False))
            self.assertTrue(math.isnan(estimated[Points2D].get_x(P.nose)))
            self.assertEqual(estimated[Points2D].get_score(P.nose), 0.0)
            crossing.set(estimated)
            tick = crossing.update(10.0 + i * FRAME + 0.01)
            assert tick is not None
            out = extractor.process(tick)
            if math.isnan(out[Points2D].get_x(P.nose)):
                self.assertEqual(out[Points2D].get_score(P.nose), 0.0)
                break
            self.assertAlmostEqual(out[Points2D].get_x(P.nose), 0.5, places=4)
            shown.append(out[Points2D].get_score(P.nose))
        self.assertGreater(len(shown), 25)                               # carried for more than a second
        self.assertLess(len(shown), 500)                                 # and lost in the end
        self.assertTrue(all(b <= a for a, b in zip(shown, shown[1:])))   # fading
        self.assertLess(shown[-1], 0.2)

    def test_pose_without_a_box_has_no_points(self) -> None:
        out = PointsFromImagePointsExtractor().process(_pose(10.0, 0.5, 1.0, box=None))
        self.assertEqual(out[Points2D].valid_count, 0)
        self.assertTrue(np.all(out[Points2D].scores == 0.0))

    def test_to_box_reverses_to_image(self) -> None:
        values = np.full((N, 2), np.nan, dtype=np.float32)
        scores = np.zeros(N, dtype=np.float32)
        values[P.nose], scores[P.nose] = (0.25, 0.75), 0.6
        points = Points2D(values, scores)
        back = points.to_image(BOX)
        np.testing.assert_allclose(ImagePoints2D(back.values.copy(), back.scores.copy()).to_box(BOX)[P.nose], [0.25, 0.75], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
