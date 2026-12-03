"""The OAK4's Straighten: the grey frame's device warp built from the warp's calibration, the IMU's raw reading written
on the button only. Runs without a device, on a depthai 3 install."""

import unittest
from unittest.mock import MagicMock, patch

from modules.camera import ReprojectionPlacement
from modules.camera.oak4 import WarpSettings
from modules.camera.oak4 import pipeline as oak4_pipeline
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.settings import Oak4CameraSettings


def grey() -> Oak4CameraSettings:
    settings = Oak4CameraSettings(device_id='A', color=False, view_tilt=16.0)
    settings.roll_offset = 0.5
    return settings


def grey_camera(settings: Oak4CameraSettings, warp: WarpSettings) -> Camera:
    return Camera(settings, warp=warp, reprojection_placement=ReprojectionPlacement.CAMERA)


class GreyWarpTest(unittest.TestCase):
    def test_a_first_open_is_at_0_and_0(self) -> None:
        camera = grey_camera(grey(), WarpSettings())
        camera._set_orientation()
        self.assertEqual(camera.mount_config.tilt, 0.0)
        self.assertAlmostEqual(camera.mount_config.roll, -0.5)          # less roll_offset
        camera.readings.tilt_measured, camera.readings.roll_measured = 0.0, -0.5
        self.assertEqual(camera.mount_deviation(), (0.0, 0.0))

    def test_the_grey_mesh_is_built_from_the_calibration(self) -> None:
        camera = grey_camera(grey(), WarpSettings(tilt_calibrated=10.0, roll_calibrated=3.0))
        camera._set_orientation()
        self.assertEqual((camera.mount_config.tilt, camera.mount_config.roll), (10.0, 2.5))
        built: list[tuple] = []
        real = oak4_pipeline.warp_reprojection_of

        def recorded(*args, **kwargs):
            built.append(args)
            return real(*args, **kwargs)
        with patch.object(oak4_pipeline, 'warp_reprojection_of', recorded):
            oak4_pipeline.add_warp(MagicMock(), MagicMock(), (1280, 800), (1280, 800), camera.mount_config)
        mount = built[0][3]
        self.assertEqual((mount.tilt, mount.roll), (10.0, 2.5))   # the tilt and roll the warp undoes

    def test_tilt_correction_off_looks_at_the_view_tilt_level(self) -> None:
        settings = grey()
        settings.tilt_correction = False
        camera = grey_camera(settings, WarpSettings(tilt_calibrated=10.0, roll_calibrated=3.0))
        camera._set_orientation()
        self.assertEqual((camera.mount_config.tilt, camera.mount_config.roll), (16.0, 0.0))


class StraightenTest(unittest.TestCase):
    def test_the_reading_is_written_on_the_button_only(self) -> None:
        warp = WarpSettings()
        camera = grey_camera(grey(), warp)
        camera.mount_readout.tilt, camera.mount_readout.roll = 12.0, 91.0
        warp.bind(WarpSettings.straighten, camera._on_straighten)          # as `start()` binds it
        self.addCleanup(warp.unbind, WarpSettings.straighten, camera._on_straighten)
        WarpSettings.straighten.fire(warp)
        self.assertTrue(camera._straighten.is_set())
        self.assertEqual(warp.tilt_calibrated, 0.0)                 # the callback only sets the event
        self.assertTrue(camera._calibrate())
        self.assertEqual((warp.tilt_calibrated, warp.roll_calibrated), (12.0, 91.0))

    def test_without_an_imu_reading_nothing_is_written(self) -> None:
        warp = WarpSettings()
        camera = grey_camera(grey(), warp)
        with self.assertLogs('modules.camera.oak_device.straighten', 'WARNING'):
            self.assertFalse(camera._calibrate())
        self.assertEqual(warp.tilt_calibrated, 0.0)


if __name__ == '__main__':
    unittest.main()
