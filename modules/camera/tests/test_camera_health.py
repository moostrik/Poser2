"""What the cameras' health publishes for the pinned bar: the link the cameras really opened on, the mount and
rate verdicts, and the slowest latency. It reads plain settings objects, so the interesting cases (a rig with no IMU,
one camera out of four off) need no hardware."""

import math
import unittest

from modules.camera import CameraHealth, CameraHealthSettings, RigCameraSettings, mount_deviation, fps_deviation


def published_link(*links: str) -> str:
    cameras: list[RigCameraSettings] = [RigCameraSettings() for _ in links]
    for camera, link in zip(cameras, links):
        camera.readings.link = link
    settings = CameraHealthSettings()
    CameraHealth(cameras, settings).update(0.0)
    return settings.link


class PublishedLinkTest(unittest.TestCase):
    def test_one_camera_shows_its_link(self) -> None:
        self.assertEqual(published_link('USB'), 'USB')

    def test_cameras_on_one_link_show_it_once(self) -> None:
        self.assertEqual(published_link('USB', 'USB'), 'USB')

    def test_cameras_on_two_links_show_both(self) -> None:
        self.assertEqual(published_link('USB', 'ETHERNET'), 'ETHERNET, USB')

    def test_a_backend_without_a_link_shows_none(self) -> None:
        self.assertEqual(published_link(''), '')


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
    return settings.mount


def _camera_fps(rates: list[float], configured_fps: float = 30.0) -> bool:
    cameras: list[RigCameraSettings] = []
    for rate in rates:
        camera = RigCameraSettings()
        camera.fps = configured_fps
        camera.readings.video_fps = rate
        cameras.append(camera)
    settings = CameraHealthSettings()
    CameraHealth(cameras, settings).update(0.0)
    return settings.camera_fps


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


class TestPinnedLatency(unittest.TestCase):
    def test_the_slowest_camera_is_published(self) -> None:
        cameras: list[RigCameraSettings] = []
        for video, depth in [(26.0, 47.0), (28.0, 44.0)]:
            camera = RigCameraSettings()
            camera.readings.video_latency = video
            camera.readings.depth_latency = depth
            cameras.append(camera)
        settings = CameraHealthSettings()
        CameraHealth(cameras, settings).update(0.0)
        self.assertEqual(settings.video_latency, 28.0)
        self.assertEqual(settings.depth_latency, 47.0)


class TestDropWarnings(unittest.TestCase):
    def test_rises_within_one_second_give_one_warning_with_their_sum(self) -> None:
        camera = RigCameraSettings()
        health = CameraHealth([camera], CameraHealthSettings())
        health.update(10.0)                             # nothing dropped yet: nothing said
        with self.assertLogs('modules.utils.drop_warning', 'WARNING') as logs:
            camera.readings.dropped_depth = 2
            health.update(11.0)
            camera.readings.dropped_depth = 5
            health.update(11.4)
            camera.readings.dropped_depth = 6
            health.update(12.1)
        self.assertEqual(logs.output, ['WARNING:modules.utils.drop_warning:Camera 0 dropped_depth: 2 dropped',
                                       'WARNING:modules.utils.drop_warning:Camera 0 dropped_depth: 4 dropped'])

    def test_a_second_without_a_rise_says_nothing(self) -> None:
        camera = RigCameraSettings()
        camera.readings.dropped_tracklets = 3
        health = CameraHealth([camera], CameraHealthSettings())
        with self.assertLogs('modules.utils.drop_warning', 'WARNING'):
            health.update(10.0)                         # the count at the start rises from 0
        with self.assertNoLogs('modules.utils.drop_warning', 'WARNING'):
            health.update(11.5)
            health.update(13.0)


if __name__ == '__main__':
    unittest.main()
