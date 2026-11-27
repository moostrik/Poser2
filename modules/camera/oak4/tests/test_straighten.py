"""The OAK4's Straighten: the grey frame's device warp built from the calibration, the IMU's raw reading written on
the button only, nothing done for the color frame straightened on the PC. Runs without a device, on a depthai 3
install."""

import unittest
from unittest.mock import MagicMock, patch

from modules.camera import ReprojectionPlacement
from modules.camera.oak4 import pipeline as oak4_pipeline
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.settings import Oak4CameraSettings


def grey(tilt: float = 0.0, roll: float = 0.0) -> Oak4CameraSettings:
    settings = Oak4CameraSettings(device_id='A', color=False, reprojection_placement=ReprojectionPlacement.DEVICE,
                                  view_tilt=16.0, tilt_calibrated=tilt, roll_calibrated=roll)
    settings.readings.roll_offset = 0.5
    return settings


class GreyWarpTest(unittest.TestCase):
    def test_a_first_open_is_at_0_and_0(self) -> None:
        camera = Camera(grey())
        camera._set_orientation()
        self.assertEqual(camera.mount_config.tilt, 0.0)
        self.assertAlmostEqual(camera.mount_config.roll, -0.5)          # less roll_offset
        self.assertEqual(camera.readings.tilt_corrected, 0.0)

    def test_the_grey_mesh_is_built_from_the_calibration(self) -> None:
        camera = Camera(grey(tilt=10.0, roll=3.0))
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
        settings = grey(tilt=10.0, roll=3.0)
        settings.tilt_correction = False
        camera = Camera(settings)
        camera._set_orientation()
        self.assertEqual((camera.mount_config.tilt, camera.mount_config.roll), (16.0, 0.0))


class StraightenTest(unittest.TestCase):
    def test_the_reading_is_written_on_the_button_only(self) -> None:
        settings = grey()
        camera = Camera(settings)
        camera.mount_readout.tilt, camera.mount_readout.roll = 12.0, 91.0
        settings.bind(Oak4CameraSettings.straighten, camera._on_straighten)     # as `start()` binds it
        self.addCleanup(settings.unbind, Oak4CameraSettings.straighten, camera._on_straighten)
        Oak4CameraSettings.straighten.fire(settings)
        self.assertTrue(camera._straighten.is_set())
        self.assertEqual(settings.tilt_calibrated, 0.0)             # the callback only sets the event
        self.assertTrue(camera._calibrate())
        self.assertEqual((settings.tilt_calibrated, settings.roll_calibrated), (12.0, 91.0))

    def test_the_color_frame_on_the_pc_does_nothing(self) -> None:
        settings = Oak4CameraSettings(device_id='A', color=True)
        camera = Camera(settings)
        camera.mount_readout.tilt, camera.mount_readout.roll = 12.0, 91.0
        self.assertFalse(camera._calibrate())
        self.assertEqual(settings.tilt_calibrated, 0.0)

    def test_without_an_imu_reading_nothing_is_written(self) -> None:
        settings = grey()
        camera = Camera(settings)
        with self.assertLogs('modules.camera.oak_device.straighten', 'WARNING'):
            self.assertFalse(camera._calibrate())
        self.assertEqual(settings.tilt_calibrated, 0.0)


if __name__ == '__main__':
    unittest.main()
