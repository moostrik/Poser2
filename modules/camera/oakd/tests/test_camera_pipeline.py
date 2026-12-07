"""Each OAK-D builds its own pipeline from its own settings at open, a camera fed clips too. Runs without a device: the
device and its list are stubbed, the pipeline and its warp mesh are depthai's own. On a depthai 2 install (`.venv-oakd`)."""

import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules.camera import COLOR_TRACK, READINGS_TRACK, CameraResolution, CameraSettings, CameraTrackCodec, FrameReadings, ImuSettings, Projection, Rotation
from modules.recording import Capture, LineSample, SourceFrame
from modules.camera.oakd.settings import ReprojectionPlacement
from modules.camera.geometry import unroll_imu_frame
from modules.camera.oakd.imu import IMU_BOARD_ROLL
from modules.camera.tests.test_imu_readout import gravity
from modules.camera.oakd.models import ModelPipeline
from modules.camera.oakd import Camera, IrLightSettings, OakDeviceSettings, OakReprojectionSettings, OakSensorSettings, WarpSettings
from modules.camera.oakd import camera as oak_camera
from modules.camera.oakd import warp_mesh as oak_warp_mesh


def recording(cam_id: int, straightened: bool | None, readings: FrameReadings | None = None) -> Capture:
    """A recording's first capture of a camera, as the player hands it to the info callback: its color's info and
    its readings."""
    held = {h.name: h.with_info({'straightened': straightened, 'mirror': False} if h.name == COLOR_TRACK else {})
            for h in CameraTrackCodec(depth=False).headers}
    value = {'tilt': readings.tilt, 'roll': readings.roll, 'exposure': readings.exposure, 'iso': readings.iso} if readings is not None else None
    return Capture(cam_id, 1.0, SourceFrame(0, 0), {}, {}, {READINGS_TRACK: LineSample(1.0, None, {'readings': value, 'source_frame': None})}, held)


DEVICE_IDS: list[str] = ['A', 'B']


def settings() -> CameraSettings:
    return CameraSettings()


def device_settings(device_id: str) -> OakDeviceSettings:
    return OakDeviceSettings(device_id=device_id)


def reprojection(**values) -> OakReprojectionSettings:
    return OakReprojectionSettings(**values)


class CameraPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.meshes: list[list[tuple[float, float]]] = []
        real_find_warp = oak_warp_mesh.find_warp

        def find_warp(*args, **kwargs):
            mesh = real_find_warp(*args, **kwargs)
            self.meshes.append([(point.x, point.y) for point in mesh])
            return mesh
        for patcher in (patch.object(oak_camera, 'get_device_list', return_value=DEVICE_IDS),
                        patch.object(oak_camera.dai, 'Device', MagicMock()),
                        patch.object(oak_warp_mesh, 'find_warp', find_warp)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def open_all(self, cameras: list[Camera]) -> None:
        for camera in cameras:
            self.assertTrue(camera._open())
            self.addCleanup(camera._close)

    def test_two_cameras_build_two_pipelines_each_with_its_own_mesh(self) -> None:
        cameras: list[Camera] = [Camera(settings(), 0, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection()), Camera(settings(), 1, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('B'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection(mirror=True))]
        self.open_all(cameras)
        self.assertIsNot(cameras[0].pipeline, cameras[1].pipeline)
        self.assertEqual(len(self.meshes), 2)
        self.assertNotEqual(self.meshes[0], self.meshes[1])

    def test_one_camera_builds_one_pipeline(self) -> None:
        camera = Camera(settings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())
        self.open_all([camera])
        self.assertIsNotNone(camera.pipeline)
        self.assertEqual(len(self.meshes), 1)

    def test_clip_cameras_build_their_own_pipelines(self) -> None:
        player = MagicMock()
        cameras: list[Camera] = []
        for cam_id, mirror in enumerate((False, True)):
            camera = Camera(settings(), cam_id, clips=player, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings(DEVICE_IDS[cam_id]), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection(mirror=mirror))
            camera._info_callback(recording(cam_id, False))          # raw clips: through the warp
            cameras.append(camera)
        self.open_all(cameras)
        self.assertIsNot(cameras[0].pipeline, cameras[1].pipeline)
        self.assertEqual(len(self.meshes), 2)

    def test_a_raw_chunk_is_warped_and_a_straight_one_not(self) -> None:
        for straightened, meshes in ((False, 1), (True, 0), (None, 0)):
            self.meshes.clear()
            camera = Camera(settings(), clips=MagicMock(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())
            camera._info_callback(recording(0, straightened))
            self.open_all([camera])
            self.assertEqual(len(self.meshes), meshes, f'straightened {straightened}')

    def test_close_drops_the_pipeline(self) -> None:
        camera = Camera(settings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())
        self.assertTrue(camera._open())
        camera._close()
        self.assertIsNone(camera.pipeline)


class PcTest(unittest.TestCase):
    """At PC the device does not warp: the raw frames carry the reprojection and the mirror the PC straightens them
    by, at `view_tilt` until the IMU reads, and anew when it moves `TILT_STEP`."""

    def setUp(self) -> None:
        self.meshes: list[int] = []
        real_find_warp = oak_warp_mesh.find_warp

        def find_warp(*args, **kwargs):
            self.meshes.append(1)
            return real_find_warp(*args, **kwargs)
        for patcher in (patch.object(oak_camera, 'get_device_list', return_value=DEVICE_IDS),
                        patch.object(oak_camera.dai, 'Device', MagicMock()),
                        patch.object(oak_warp_mesh, 'find_warp', find_warp)):
            patcher.start()
            self.addCleanup(patcher.stop)
        at_pc = settings()
        at_pc_reprojection = reprojection(mirror=True, reprojection_placement=ReprojectionPlacement.PC,
                                          frame_height=1152)
        self.camera = Camera(at_pc, projection=Projection.CYLINDRICAL, fov=127.0, view_tilt=16.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=at_pc_reprojection)
        self.assertTrue(self.camera._open())
        self.addCleanup(self.camera._close)

    def test_the_raw_frame_carries_its_reprojection_and_mirror(self) -> None:
        self.assertEqual(self.meshes, [])                              # no warp on the device
        reprojection = self.camera._reprojection
        assert reprojection is not None
        self.assertEqual(reprojection.source_size, self.camera.src_size)
        self.assertEqual(reprojection.size, self.camera.out_size)
        self.assertNotEqual(reprojection.size, reprojection.source_size)
        self.assertTrue(self.camera.mirror_on_pc)
        self.assertEqual(self.camera.mount_config.tilt, 16.0)

    def test_the_reprojection_follows_the_imu_by_the_step(self) -> None:
        self.camera.imu.hold(10.25, 0.0)
        self.camera.update(1.0)
        assert self.camera.status().deviation is not None
        self.assertTrue(math.isnan(self.camera.status().deviation[0]))     # at the view tilt: nothing corrected yet
        self.camera._follow_imu(10.0, 0.0)
        first = self.camera._reprojection
        self.assertEqual(self.camera.mount_config.tilt, 10.0)
        self.camera.update(2.0)
        self.assertEqual(self.camera.status().deviation, (0.25, 0.0))
        self.camera._follow_imu(10.1, 0.0)
        self.assertIs(self.camera._reprojection, first)                # below the step
        self.camera._follow_imu(10.5, 0.0)
        self.assertIsNot(self.camera._reprojection, first)

    def test_the_correction_takes_tilt_and_roll_less_the_zero_offset_both(self) -> None:
        at_pc_reprojection = reprojection(reprojection_placement=ReprojectionPlacement.PC)
        camera = Camera(settings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(zero_tilt=1.0, zero_roll=-2.0), sensor=OakSensorSettings(), reprojection=at_pc_reprojection)
        self.assertTrue(camera._open())
        self.addCleanup(camera._close)
        camera.imu.imu_rotation = None
        sample = unroll_imu_frame(gravity(11.0, 3.0), -IMU_BOARD_ROLL)
        camera._imu_callback(SimpleNamespace(packets=[SimpleNamespace(acceleroMeter=SimpleNamespace(
            x=sample[0], y=sample[1], z=sample[2]))]))
        self.assertAlmostEqual(camera.mount_config.tilt, 10.0, places=6)
        self.assertAlmostEqual(camera.mount_config.roll, 5.0, places=6)


class RefusalTest(unittest.TestCase):
    """A camera refuses a sensor mode its sensor does not have; a group its device cannot run is left alone."""

    def test_a_mono_camera_refuses_a_color_only_mode(self) -> None:
        mono, mono_reprojection = settings(), reprojection()
        with self.assertRaisesRegex(ValueError, 'OAK-D A: resolution P1080 is not built for a mono camera'):
            Camera(mono, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'),
                   imu=ImuSettings(), sensor=OakSensorSettings(resolution=CameraResolution.P1080), reprojection=mono_reprojection)

    def test_a_device_without_ir_lights_opens_without_an_ir_stage(self) -> None:
        device = MagicMock()
        device.getIrDrivers.return_value = []
        with patch.object(oak_camera, 'get_device_list', return_value=DEVICE_IDS), \
                patch.object(oak_camera.dai, 'Device', MagicMock(return_value=device)):
            camera = Camera(settings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(),
                            ir_lights=IrLightSettings(dot_projector=0.5), reprojection=reprojection())
            self.assertTrue(camera._open())
            self.assertIsNone(camera.ir_lights)
            device.setIrLaserDotProjectorIntensity.assert_not_called()
            camera._close()

    def test_a_device_with_ir_lights_takes_them(self) -> None:
        device = MagicMock()
        device.getIrDrivers.return_value = [('LM3644', 2, 0x63)]
        with patch.object(oak_camera, 'get_device_list', return_value=DEVICE_IDS), \
                patch.object(oak_camera.dai, 'Device', MagicMock(return_value=device)):
            camera = Camera(settings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(),
                            ir_lights=IrLightSettings(dot_projector=0.5), reprojection=reprojection())
            self.assertTrue(camera._open())
            self.assertIsNotNone(camera.ir_lights)
            device.setIrLaserDotProjectorIntensity.assert_called_with(0.5)
            camera._close()


class ModelPipelineTest(unittest.TestCase):
    def test_every_model_pipeline_opens(self) -> None:
        for model_pipeline in ModelPipeline:
            self.assertEqual(Camera(CameraSettings(), model_pipeline=model_pipeline, detector=MagicMock(), projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(device_id='A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection()).model_pipeline, model_pipeline)

    def test_the_detector_refuses_an_app_without_its_thresholds(self) -> None:
        with self.assertRaisesRegex(ValueError, 'PERSONS takes the thresholds'):
            Camera(CameraSettings(), model_pipeline=ModelPipeline.PERSONS, projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(device_id='A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())


class ProjectionTest(unittest.TestCase):
    def test_a_panorama_refuses_a_camera_without_its_strip_width(self) -> None:
        with self.assertRaisesRegex(ValueError, 'CYLINDRICAL frame takes the strip width'):
            Camera(CameraSettings(), projection=Projection.CYLINDRICAL, device=OakDeviceSettings(device_id='A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())

    def test_a_perspective_camera_needs_no_strip_width(self) -> None:
        Camera(CameraSettings(), projection=Projection.PERSPECTIVE, device=OakDeviceSettings(device_id='A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())


class OrientationAtOpenTest(unittest.TestCase):
    """The warp at open undoes the calibration Straighten wrote less the IMU's zero offset, the roll less the rotation too; a camera
    never straightened opens at 0 and 0."""

    def setUp(self) -> None:
        for patcher in (patch.object(oak_camera, 'get_device_list', return_value=DEVICE_IDS),
                        patch.object(oak_camera.dai, 'Device', MagicMock())):
            patcher.start()
            self.addCleanup(patcher.stop)

    def camera(self, rotation: Rotation = Rotation.DEG_0, clips: MagicMock | None = None, tilt: float = 0.0, roll: float = 0.0) -> Camera:
        camera_settings_reprojection = reprojection(rotation=rotation)
        camera = Camera(settings(), clips=clips, warp=WarpSettings(tilt_calibrated=tilt, roll_calibrated=roll), projection=Projection.CYLINDRICAL, fov=127.0, view_tilt=16.0, device=device_settings('A'), imu=ImuSettings(zero_tilt=1.0, zero_roll=0.5), sensor=OakSensorSettings(), reprojection=camera_settings_reprojection)
        self.assertTrue(camera._open())
        self.addCleanup(camera._close)
        return camera

    def test_the_calibration_is_undone(self) -> None:
        camera = self.camera(rotation=Rotation.DEG_180, tilt=14.0, roll=182.0)
        self.assertEqual((camera.mount_config.view_tilt, camera.mount_config.tilt), (16.0, 13.0))     # less the zero offset
        self.assertAlmostEqual(camera.mount_config.roll, 1.5)          # less the zero offset and the rotation
        camera.imu.hold(14.0, 181.0)                                    # the zero offset off, the rotation held
        camera.update(1.0)
        assert camera.status().deviation is not None
        tilt, roll = camera.status().deviation
        self.assertEqual(tilt, 1.0)
        self.assertAlmostEqual(roll, -0.5)

    def test_the_mesh_is_built_from_the_calibration(self) -> None:
        level = self.camera()
        tilted = self.camera(tilt=10.0, roll=3.0)
        self.assertNotEqual(level.mount_config, tilted.mount_config)
        self.assertEqual((tilted.mount_config.tilt, tilted.mount_config.roll), (9.0, 2.5))

    def test_a_first_open_undoes_only_the_zero_offset(self) -> None:
        camera = self.camera()
        self.assertEqual(camera.mount_config.tilt, -1.0)
        self.assertAlmostEqual(camera.mount_config.roll, -0.5)          # less the zero offset
        camera.imu.hold(-1.0, -0.5)
        camera.update(1.0)
        self.assertEqual(camera.status().deviation, (0.0, 0.0))

    def test_a_clip_camera_takes_no_calibration(self) -> None:
        camera = self.camera(clips=MagicMock(), tilt=14.0, roll=2.0)
        self.assertEqual((camera.mount_config.tilt, camera.mount_config.roll), (16.0, 0.0))

    def test_raw_clips_are_warped_at_the_recording_s_first_reading(self) -> None:
        camera = self.clip_camera(recording(0, False, FrameReadings(14.0, 181.0, 1000, 100)), rotation=Rotation.DEG_180)
        self.assertEqual(camera.mount_config.tilt, 14.0)
        self.assertAlmostEqual(camera.mount_config.roll, 1.0)          # the recorded roll has the zero offset off; less the rotation

    def test_raw_clips_without_a_recorded_reading_are_warped_at_the_view_tilt_level(self) -> None:
        camera = self.clip_camera(recording(0, False))
        self.assertEqual((camera.mount_config.tilt, camera.mount_config.roll), (16.0, 0.0))

    def clip_camera(self, info: Capture, rotation: Rotation = Rotation.DEG_0) -> Camera:
        camera_settings = settings()
        camera_settings_reprojection = reprojection(rotation=rotation)
        camera = Camera(camera_settings, clips=MagicMock(), projection=Projection.CYLINDRICAL, fov=127.0, view_tilt=16.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=camera_settings_reprojection)
        camera._info_callback(info)
        self.assertTrue(camera._wake.wait(time.perf_counter() + 0.1))     # the info woke the first open
        self.assertTrue(camera._open())
        self.addCleanup(camera._close)
        return camera


class StraightenTest(unittest.TestCase):
    """Straighten writes the IMU's raw reading into the warp's calibration, on the button only; a camera without the
    warp's group has no Straighten."""

    def setUp(self) -> None:
        self.warp = WarpSettings()
        self.camera = Camera(settings(), warp=self.warp, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())
        self.camera.imu.raw = (12.0, 91.0)

    def test_the_reading_is_written_on_the_button_only(self) -> None:
        self.assertEqual((self.warp.tilt_calibrated, self.warp.roll_calibrated), (0.0, 0.0))
        self.warp.bind(WarpSettings.straighten, self.camera._on_straighten)     # as `start()` binds it
        self.addCleanup(self.warp.unbind, WarpSettings.straighten, self.camera._on_straighten)
        WarpSettings.straighten.fire(self.warp)
        self.assertTrue(self.camera._straighten.is_set())
        self.assertEqual(self.warp.tilt_calibrated, 0.0)          # the callback only sets the event
        self.assertTrue(self.camera._calibrate())
        self.assertEqual((self.warp.tilt_calibrated, self.warp.roll_calibrated), (12.0, 91.0))

    def test_without_an_imu_reading_nothing_is_written(self) -> None:
        self.camera.imu.raw = (float('nan'), 91.0)
        with self.assertLogs('modules.camera.oak_device.straighten', 'WARNING'):
            self.assertFalse(self.camera._calibrate())
        self.assertEqual(self.warp.tilt_calibrated, 0.0)

    def test_at_pc_nothing_is_written(self) -> None:
        pc_warp = WarpSettings()
        pc_camera = Camera(settings(), warp=pc_warp, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection(reprojection_placement=ReprojectionPlacement.PC))
        pc_camera.imu.raw = (12.0, 91.0)
        self.assertFalse(pc_camera._calibrate())
        self.assertEqual(pc_warp.tilt_calibrated, 0.0)

    def test_clips_and_tilt_correction_off_do_nothing(self) -> None:
        clip_camera = Camera(settings(), clips=MagicMock(), warp=WarpSettings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())
        clip_camera.imu.raw = (12.0, 91.0)
        self.assertFalse(clip_camera._calibrate())
        off, off_reprojection = settings(), reprojection(tilt_correction=False)
        off_warp = WarpSettings()
        off_camera = Camera(off, warp=off_warp, projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=off_reprojection)
        off_camera.imu.raw = (12.0, 91.0)
        self.assertFalse(off_camera._calibrate())
        self.assertEqual(off_warp.tilt_calibrated, 0.0)

    def test_a_camera_without_the_warp_s_group_binds_no_straighten(self) -> None:
        camera = Camera(settings(), projection=Projection.CYLINDRICAL, fov=127.0, device=device_settings('A'), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=reprojection())
        camera.start()
        camera.stop()
        camera.join(timeout=5)
        self.assertIsNone(camera.warp)


if __name__ == '__main__':
    unittest.main()
