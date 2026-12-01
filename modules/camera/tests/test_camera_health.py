"""The cameras' health: the mount and rate verdicts, the badge they make and its log line. It reads plain settings
objects, so the interesting cases (a rig with no IMU, one camera out of four off) need no hardware."""

import math
import unittest

from modules.camera import CameraHealth, CameraHealthSettings, RigCameraSettings, mount_deviation, fps_deviation
from modules.utils import Verdict


def _cameras(readings: list[tuple[float, float]], corrected: tuple[float, float] = (12.0, 0.5),
             rotation: int = 0) -> list[RigCameraSettings]:
    """Cameras whose straight image is corrected for `corrected` (tilt, roll past the rotation), reading `readings`."""
    cameras: list[RigCameraSettings] = []
    for tilt_measured, roll_measured in readings:
        camera = RigCameraSettings(rotation=rotation)
        camera.readings.tilt_corrected, camera.readings.roll_corrected = corrected
        camera.readings.tilt_measured = tilt_measured
        camera.readings.roll_measured = roll_measured
        cameras.append(camera)
    return cameras


def _mount(readings: list[tuple[float, float]]) -> bool:
    settings = CameraHealthSettings()
    CameraHealth(_cameras(readings), settings).update(0.0)
    return settings.mount == Verdict.GREEN


def _camera_fps(rates: list[float], configured_fps: float = 30.0) -> bool:
    cameras: list[RigCameraSettings] = []
    for rate in rates:
        camera = RigCameraSettings()
        camera.fps = configured_fps
        camera.readings.video_fps = rate
        cameras.append(camera)
    settings = CameraHealthSettings()
    CameraHealth(cameras, settings).update(0.0)
    return settings.camera_fps == Verdict.GREEN


class TestMountCheck(unittest.TestCase):
    NAN: float = float('nan')

    def test_deviation_is_the_reading_less_the_correction_signed(self) -> None:
        tilt, roll = mount_deviation(_cameras([(10.5, -1.5)])[0])
        self.assertAlmostEqual(tilt, -1.5)
        self.assertAlmostEqual(roll, -2.0)

    def test_the_roll_deviation_is_past_the_rotation(self) -> None:
        tilt, roll = mount_deviation(_cameras([(12.0, -179.0)], rotation=180)[0])     # the IMU's roll holds the rotation
        self.assertAlmostEqual(tilt, 0.0)
        self.assertAlmostEqual(roll, 0.5)

    def test_deviation_is_nan_without_a_reading(self) -> None:
        tilt, roll = mount_deviation(_cameras([(self.NAN, self.NAN)])[0])
        self.assertTrue(math.isnan(tilt))
        self.assertTrue(math.isnan(roll))

    def test_deviation_is_nan_without_a_correction(self) -> None:
        tilt, roll = mount_deviation(_cameras([(12.0, 0.5)], corrected=(self.NAN, self.NAN))[0])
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


class TestCameraFpsCheck(unittest.TestCase):
    def test_deviation_is_a_signed_fraction(self) -> None:
        camera = RigCameraSettings()
        camera.fps = 30.0
        camera.readings.video_fps = 27.0
        self.assertAlmostEqual(fps_deviation(camera), -0.1)

    def test_within_five_percent_is_ok(self) -> None:
        self.assertTrue(_camera_fps([30.0, 28.6, 31.4]))

    def test_one_camera_slow_is_a_warning(self) -> None:
        self.assertFalse(_camera_fps([30.0, 28.4, 30.0]))

    def test_one_camera_fast_is_a_warning(self) -> None:
        self.assertFalse(_camera_fps([30.0, 31.6, 30.0]))

    def test_no_frames_is_a_warning(self) -> None:
        self.assertFalse(_camera_fps([0.0]))


class TestVerdict(unittest.TestCase):
    """The badge holds when its three verdicts do; as it turns red one line names the cameras off and their checks."""

    @staticmethod
    def cameras() -> list[RigCameraSettings]:
        cameras = _cameras([(12.0, 0.5), (12.0, 0.5)])
        for camera in cameras:
            camera.fps = 30.0
            camera.readings.video_fps = camera.readings.video_low_fps = 30.0
        return cameras

    def test_the_badge_holds_when_its_verdicts_do(self) -> None:
        settings = CameraHealthSettings()
        with self.assertNoLogs('modules.camera.camera_health', 'WARNING'):
            CameraHealth(self.cameras(), settings).update(0.0)
        self.assertEqual({settings.camera, settings.mount, settings.camera_fps, settings.video_rate}, {Verdict.GREEN})

    def test_as_it_turns_red_the_log_names_the_camera_and_its_checks_once(self) -> None:
        cameras, settings = self.cameras(), CameraHealthSettings()
        health = CameraHealth(cameras, settings)
        health.update(0.0)
        cameras[1].readings.video_low_fps = 10.0
        with self.assertLogs('modules.camera.camera_health', 'WARNING') as logs:
            health.update(1.0)
            health.update(2.0)
        self.assertEqual([line.getMessage() for line in logs.records], ['Camera health: camera 1: 1% low 10.0 fps of 30'])
        self.assertEqual((settings.camera, settings.video_rate, settings.camera_fps, settings.mount), (Verdict.RED, Verdict.RED, Verdict.GREEN, Verdict.GREEN))

    def test_it_has_its_verdicts_and_no_numbers(self) -> None:
        self.assertEqual(list(CameraHealthSettings().fields), ['camera', 'mount', 'camera_fps', 'video_rate'])


if __name__ == '__main__':
    unittest.main()
