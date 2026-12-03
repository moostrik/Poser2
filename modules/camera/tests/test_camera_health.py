"""The cameras' health: the mount, rate and track verdicts, the badge they make and its log line. It reads plain settings
objects and asks stand-in cameras their mount, so the interesting cases (a rig with no IMU, one camera out of four off)
need no hardware."""

import math
import unittest

from modules.camera import CameraHealth, CameraHealthSettings, DepthReadings, RigCameraReadings, RigCameraSettings, mount_deviation, fps_deviation
from modules.settings import Group
from modules.utils import Verdict


class _Source:
    """A camera whose straight image is corrected for `corrected` (tilt, roll past the rotation)."""

    def __init__(self, camera: RigCameraSettings, corrected: tuple[float, float] = (12.0, 0.5)) -> None:
        self.camera: RigCameraSettings = camera
        self.corrected: tuple[float, float] = corrected

    def mount_deviation(self) -> tuple[float, float]:
        return mount_deviation(self.camera.readings, int(self.camera.rotation), *self.corrected)


def _sources(cameras: list[RigCameraSettings]) -> list[_Source]:
    return [_Source(camera) for camera in cameras]


def _cameras(readings: list[tuple[float, float]], rotation: int = 0) -> list[RigCameraSettings]:
    """Cameras reading `readings` (tilt, roll)."""
    cameras: list[RigCameraSettings] = []
    for tilt_measured, roll_measured in readings:
        camera = RigCameraSettings(rotation=rotation)
        camera.readings.tilt_measured = tilt_measured
        camera.readings.roll_measured = roll_measured
        cameras.append(camera)
    return cameras


def _mount(readings: list[tuple[float, float]]) -> bool:
    return _judged(_cameras(readings)).mount == Verdict.GREEN


def _judged(cameras: list[RigCameraSettings]) -> CameraHealthSettings:
    """The verdicts after the start."""
    settings = CameraHealthSettings()
    health = CameraHealth(cameras, _sources(cameras), settings)
    health.update(0.0)
    health.update(10.0)
    return settings


def _rates(rates: list[float], configured_fps: float = 30.0, running: bool = True) -> Verdict:
    """The verdict on cameras at `rates`, without a mount reading."""
    cameras: list[RigCameraSettings] = []
    for rate in rates:
        camera = RigCameraSettings()
        camera.fps = configured_fps
        camera.readings.video_fps = rate
        camera.readings.running = running
        cameras.append(camera)
    return _judged(cameras).camera


class TestMountCheck(unittest.TestCase):
    NAN: float = float('nan')

    def test_deviation_is_the_reading_less_the_correction_signed(self) -> None:
        tilt, roll = _Source(_cameras([(10.5, -1.5)])[0]).mount_deviation()
        self.assertAlmostEqual(tilt, -1.5)
        self.assertAlmostEqual(roll, -2.0)

    def test_the_roll_deviation_is_past_the_rotation(self) -> None:
        tilt, roll = _Source(_cameras([(12.0, -179.0)], rotation=180)[0]).mount_deviation()     # the IMU's roll holds the rotation
        self.assertAlmostEqual(tilt, 0.0)
        self.assertAlmostEqual(roll, 0.5)

    def test_deviation_is_nan_without_a_reading(self) -> None:
        tilt, roll = _Source(_cameras([(self.NAN, self.NAN)])[0]).mount_deviation()
        self.assertTrue(math.isnan(tilt))
        self.assertTrue(math.isnan(roll))

    def test_deviation_is_nan_without_a_correction(self) -> None:
        tilt, roll = _Source(_cameras([(12.0, 0.5)])[0], corrected=(self.NAN, self.NAN)).mount_deviation()
        self.assertTrue(math.isnan(tilt))
        self.assertTrue(math.isnan(roll))

    def test_no_imu_anywhere_is_not_a_warning(self) -> None:
        self.assertTrue(_mount([(self.NAN, self.NAN)] * 4))

    def test_all_within_the_tilt_step_is_ok(self) -> None:
        self.assertTrue(_mount([(12.2, 0.4), (11.8, 0.7), (12.0, 0.5), (12.1, 0.3)]))

    def test_a_tilt_moved_past_the_tilt_step_is_a_warning(self) -> None:
        self.assertFalse(_mount([(12.0, 0.5), (12.3, 0.5), (12.0, 0.5), (12.0, 0.5)]))

    def test_a_roll_moved_past_the_tilt_step_is_a_warning(self) -> None:
        self.assertFalse(_mount([(12.0, 0.5), (12.0, 0.2), (12.0, 0.5), (12.0, 0.5)]))

    def test_a_camera_without_imu_does_not_spoil_ok(self) -> None:
        self.assertTrue(_mount([(12.0, 0.5), (self.NAN, self.NAN), (12.1, 0.6), (12.0, 0.4)]))

    def test_a_camera_without_a_source_has_no_mount_to_judge(self) -> None:
        cameras = _cameras([(12.0, 0.5), (20.0, 5.0)])
        settings = CameraHealthSettings()
        health = CameraHealth(cameras, _sources(cameras[:1]), settings)
        health.update(0.0)
        health.update(10.0)
        self.assertEqual(settings.mount, Verdict.GREEN)


class TestRateCheck(unittest.TestCase):
    def test_deviation_is_a_signed_fraction(self) -> None:
        camera = RigCameraSettings()
        camera.fps = 30.0
        camera.readings.video_fps = 27.0
        self.assertAlmostEqual(fps_deviation(camera), -0.1)

    def test_within_five_percent_is_ok(self) -> None:
        self.assertEqual(_rates([30.0, 28.6, 31.4]), Verdict.GREEN)

    def test_one_camera_slow_is_amber(self) -> None:
        self.assertEqual(_rates([30.0, 28.4, 30.0]), Verdict.AMBER)

    def test_one_camera_fast_is_amber(self) -> None:
        self.assertEqual(_rates([30.0, 31.6, 30.0]), Verdict.AMBER)

    def test_a_camera_that_does_not_run_is_red(self) -> None:
        self.assertEqual(_rates([30.0], running=False), Verdict.RED)
        self.assertEqual(_rates([0.0], running=False), Verdict.RED)


class TestVerdict(unittest.TestCase):
    """The badge is the worse of its verdicts; as it turns worse one line names the cameras off and their checks."""

    @staticmethod
    def cameras() -> list[RigCameraSettings]:
        cameras = _cameras([(12.0, 0.5), (12.0, 0.5)])
        for camera in cameras:
            camera.fps = 30.0
            camera.readings.video_fps = 30.0
            camera.readings.running = True
        return cameras

    def test_it_is_grey_for_10_s(self) -> None:
        settings = CameraHealthSettings()
        health = CameraHealth([RigCameraSettings()], [], settings)
        with self.assertNoLogs('modules.camera.camera_health', 'WARNING'):
            health.update(100.0)
            health.update(109.9)
        self.assertEqual({settings.camera, settings.mount}, {Verdict.GREY})
        with self.assertLogs('modules.camera.camera_health', 'WARNING'):
            health.update(110.0)
        self.assertEqual(settings.camera, Verdict.RED)

    def test_it_is_green_when_its_checks_are(self) -> None:
        cameras = self.cameras()
        cameras[1].readings.video_fps = 29.0
        with self.assertNoLogs('modules.camera.camera_health', 'WARNING'):
            settings = _judged(cameras)
        self.assertEqual({settings.camera, settings.mount}, {Verdict.GREEN})

    def test_a_mount_that_is_off_is_amber(self) -> None:
        cameras = self.cameras()
        cameras[0].readings.tilt_measured = 13.0
        settings = _judged(cameras)
        self.assertEqual((settings.camera, settings.mount), (Verdict.AMBER, Verdict.AMBER))

    def test_as_it_turns_worse_the_log_names_the_camera_and_its_checks_once(self) -> None:
        cameras, settings = self.cameras(), CameraHealthSettings()
        health = CameraHealth(cameras, _sources(cameras), settings)
        health.update(0.0)
        health.update(10.0)
        cameras[1].readings.video_fps = 20.0
        with self.assertLogs('modules.camera.camera_health', 'WARNING') as logs:
            health.update(11.0)
            health.update(12.0)
        cameras[1].readings.running = False
        with self.assertLogs('modules.camera.camera_health', 'WARNING') as red:
            health.update(13.0)
            health.update(14.0)
        self.assertEqual([line.getMessage() for line in logs.records], ['Camera health: camera 1: video 20.0 fps of 30'])
        self.assertEqual([line.getMessage() for line in red.records], ['Camera health: camera 1: not running'])
        self.assertEqual((settings.camera, settings.mount), (Verdict.RED, Verdict.GREEN))


class _DepthReadings(DepthReadings, RigCameraReadings):
    """A rig camera's readings and its depth's."""


class _DepthCamera(RigCameraSettings):
    readings: Group[_DepthReadings] = Group(_DepthReadings)


class TestTracks(unittest.TestCase):
    """A track the app plays whose rate is off the camera's fps turns the badge amber, and the log names it."""

    @staticmethod
    def camera(depth: float = 30.0, tracker: float = 30.0, poses: float = 30.0) -> _DepthCamera:
        """A running camera at its rate whose depth, tracklets and poses come at `depth`, `tracker`, `poses` per s."""
        camera = _DepthCamera()
        camera.fps = 30.0
        camera.readings.running = True
        camera.readings.video_fps = 30.0
        camera.readings.depth_fps = depth
        camera.readings.tracker_fps = tracker
        camera.readings.poses_fps = poses
        return camera

    @staticmethod
    def judged(camera: RigCameraSettings, **tracks: bool) -> CameraHealthSettings:
        settings = CameraHealthSettings()
        health = CameraHealth([camera], [], settings, **tracks)
        health.update(0.0)
        health.update(10.0)
        return settings

    def test_a_camera_with_all_its_tracks_is_green(self) -> None:
        with self.assertNoLogs('modules.camera.camera_health', 'WARNING'):
            settings = self.judged(self.camera(), depth=True, tracklets=True, poses=True, players=True)
        self.assertEqual(settings.camera, Verdict.GREEN)

    def test_a_camera_without_poses_is_amber_and_names_them(self) -> None:
        with self.assertLogs('modules.camera.camera_health', 'WARNING') as logs:
            settings = self.judged(self.camera(poses=0.0), tracklets=True, poses=True)
        self.assertEqual(settings.camera, Verdict.AMBER)
        self.assertEqual([line.getMessage() for line in logs.records], ['Camera health: camera 0: poses 0.0 fps of 30'])

    def test_a_track_the_app_does_not_play_is_not_judged(self) -> None:
        self.assertEqual(self.judged(self.camera(poses=0.0, depth=10.0), tracklets=True).camera, Verdict.GREEN)

    def test_the_players_come_with_the_tracklets(self) -> None:
        with self.assertLogs('modules.camera.camera_health', 'WARNING') as logs:
            settings = self.judged(self.camera(tracker=20.0), tracklets=True, players=True)
        self.assertEqual(settings.camera, Verdict.AMBER)
        self.assertEqual([line.getMessage() for line in logs.records],
                         ['Camera health: camera 0: tracklets 20.0 fps of 30, players 20.0 fps of 30'])

    def test_depth_on_a_camera_whose_readings_have_none_is_off(self) -> None:
        camera = RigCameraSettings()
        camera.fps = 30.0
        camera.readings.running = True
        camera.readings.video_fps = 30.0
        self.assertEqual(self.judged(camera, depth=True).camera, Verdict.AMBER)

    def test_a_camera_that_stops_running_goes_red(self) -> None:
        camera, settings = self.camera(), CameraHealthSettings()
        health = CameraHealth([camera], [], settings, poses=True)
        health.update(0.0)
        health.update(10.0)
        self.assertEqual(settings.camera, Verdict.GREEN)
        camera.readings.running = False
        with self.assertLogs('modules.camera.camera_health', 'WARNING') as logs:
            health.update(11.0)
        self.assertEqual(settings.camera, Verdict.RED)
        self.assertEqual([line.getMessage() for line in logs.records], ['Camera health: camera 0: not running'])


if __name__ == '__main__':
    unittest.main()
