"""One OAK-D camera on depthai 2 (https://oak-web.readthedocs.io/), as a `CameraSource`: on its sensor, or fed
recorded clips through its own pipeline."""

import logging
import math
import time
from dataclasses import replace
from threading import Thread, Event

import depthai as dai
from numpy import ndarray

from .. import CameraResolution, ReprojectionPlacement, Reprojection, ModelChain, require_model_chain, CameraFrame, RigCameraReadings, CameraTracklet, CameraTracklets, FrameType, CameraFrameCallback, \
    TrackletCallback, ClipFrame, ClipInfo, ClipSource, FrameReadings
from ..geometry import MountConfig, MountReadout, mode_size, frame_size, delivered_height, frame_summary, \
    lens_report, correction_roll, calibrated_orientation, require_resolution, moved_a_step
from ..oak_device import capture_time, smoothed_latency, read_lens_calibration, imu_rotation_to_camera, \
    log_connected_sensors, TRACKING_STATUS, SensorControl, ColorSensorControl, IrLightControl, set_fields, \
    require_defaults, has_ir_lights
from modules.utils import Broadcast, FPS, Rect, Waker

from .clip_input import ClipInput
from .device import get_device_list
from .imu import IMU_BOARD_ROLL
from .pipeline import build_pipeline, VIDEO_STREAM, TRACKLETS_STREAM, IMU_STREAM, CONTROL_STREAM, CLIPS_STREAM, \
    SYSTEM_STREAM
from .settings import OakCameraSettings
from .warp_mesh import frame_to_sensor, warp_reprojection_of

logger = logging.getLogger(__name__)

CLIP_QUEUE_SIZE: int = 1    # the host's clip queue; a send that finds it full drops the oldest (`dropped_clips`)
RETRY_INTERVAL: float = 1.0     # s between two tries to find and open the camera


class Camera(Thread):
    """A `CameraSource` on an OAK-D: its frames, warped on the device (DEVICE) or raw with the reprojection and mirror
    the PC straightens them by (HOST), the tracklets of its detector and tracker, and its readings; with `clips`, the
    recording's frames go through the device in place of the sensor's, without its IMU and sensor controls."""

    def __init__(self, settings: OakCameraSettings, cam_id: int = 0, clips: ClipSource | None = None) -> None:
        super().__init__()
        self.stop_event = Event()
        self.running: bool = False
        self.cam_id: int = cam_id

        # SETTINGS (reactive)
        self.settings: OakCameraSettings = settings

        # FIXED SETTINGS (read from INIT fields once)
        self.device_id: str =           settings.device_id
        self.model_path: str =          settings.model_path
        self.fps: float =               settings.fps
        self.square: bool =             settings.square
        self.color: bool =              settings.color
        self.model_chain: ModelChain =  settings.model_chain
        self.resolution: CameraResolution = settings.resolution
        self.tilt_correction: bool =    settings.tilt_correction
        self.clips: ClipSource | None = clips
        self.clip_info: ClipInfo | None = None      # with clips, the recording's, before the first open
        self._wake: Waker = Waker()                 # set by `stop()`, by the clip info and by Straighten
        self._straighten: Event = Event()           # Straighten pressed, for the camera's thread
        self._missing: bool = False                 # the device was not found at the last try

        self.on_device: bool =          settings.reprojection_placement == ReprojectionPlacement.DEVICE
        require_model_chain(self.model_chain, {ModelChain.OFF, ModelChain.DETECTOR}, f'OAK-D {self.device_id}')
        require_resolution(self.color, self.resolution, f'OAK-D {self.device_id}')
        if not self.color and clips is None:
            require_defaults(settings.color_sensor, 'color_sensor', 'on a mono camera, which has no color controls',
                             f'OAK-D {self.device_id}')

        # The tilt and roll the warp undoes are set at each open (`_set_orientation`).
        self.mount: MountConfig = MountConfig(
            mount=settings.mount,
            mirror=settings.mirror,
            fov_h=settings.fov,
            projection=settings.projection,
            view_tilt=settings.view_tilt,
            tilt=settings.view_tilt,
            lens_fov=settings.lens_fov,
            lens_center_x=settings.lens_center_x,
            lens_center_y=settings.lens_center_y,
        )
        self.frame_height: int = delivered_height(self.color, self.resolution, self.mount.fov_h, self.mount.view_tilt,
                                                  self.mount.lens_fov, self.mount.lens_center, self.mount.mount)
        self.src_size: tuple[int, int] = mode_size(self.color, self.resolution)
        self.out_size: tuple[int, int] = frame_size(self.color, self.resolution, self.square, self.frame_height)
        # At HOST: the reprojection and mirror the PC straightens the frames by, made at each open and as the IMU moves
        self._reprojection: Reprojection | None = None
        self.mirror_on_host: bool = False

        # DEVICE — its pipeline is built in `_open`, its queues in `_setup_queues`; all are closed with it.
        self.pipeline: dai.Pipeline | None = None
        self.device: dai.Device | None = None
        self.queues: list[dai.DataOutputQueue | dai.DataInputQueue] = []
        self.control: SensorControl | None = None        # the camera's sensor's
        self.ir_lights: IrLightControl | None = None
        self.clip_input: ClipInput | None = None       # the open device's clip queue, with clips

        # FPS
        self.video_fps: FPS = FPS()
        self.tracklet_fps: FPS = FPS()

        # CALLBACKS (run in registration order)
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='OAK-D frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='OAK-D tracklets')

        self.mount_readout: MountReadout = MountReadout(self.settings.readings, IMU_BOARD_ROLL)

    @property
    def readings(self) -> RigCameraReadings:
        return self.settings.readings

    @property
    def connected(self) -> bool:
        return self.device is not None

    @property
    def raw_frames(self) -> bool:
        """The frames come raw off the sensor or a raw clip, not straightened by a recording's camera."""
        return self.clips is None or self.raw_clips

    @property
    def raw_clips(self) -> bool:
        """The recording's frames are not straight (`ChunkInfo.straightened` False), so the device warps them; None
        reads as straight, as the OAK-D always straightened on the device."""
        return self.clip_info is not None and self.clip_info.straightened is False

    def start(self) -> None:
        if self.clips is not None:
            self.clips.add_frame_callback(self._clip_callback)      # once: the player has no way to take it back
            self.clips.add_info_callback(self._info_callback)
        self.settings.bind(OakCameraSettings.straighten, self._on_straighten)
        super().start()

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self._wake.set()

    def run(self) -> None:
        # The thread opens and starts over when the camera was not there, its open failed, or a Straighten reopens it
        if self.clips is not None:
            logger.info(f'{self.device_id} waits for the recording to open')
            self._wake.wait(None)                   # the clip info, or a stop
        while not self.stop_event.is_set():
            reopen: bool = False
            try:
                if self._open():
                    reopen = self._wait_open()
            except Exception:
                logger.exception(f'{self.device_id} camera error')
            finally:
                self._close()
            if not reopen:
                self._wake.wait(time.perf_counter() + RETRY_INTERVAL)
        self.settings.unbind(OakCameraSettings.straighten, self._on_straighten)
        self._frame_callbacks.clear()
        self._tracklet_callbacks.clear()
        self._wake.close()

    def _wait_open(self) -> bool:
        """While the device is open: until a stop, False, or a Straighten that calibrates the warp anew, True."""
        while True:
            self._wake.wait(None)
            if self.stop_event.is_set():
                return False
            if self._straighten.is_set():
                self._straighten.clear()
                if self._calibrate():
                    return True

    # ── Open and close ─────────────────────────────────────────────────

    def _open(self) -> bool:
        device_list: list[str] = get_device_list(verbose=False)

        if self.device_id not in device_list:
            if not self._missing:                   # once until it is found, as the thread keeps looking
                logger.warning(f'{self.device_id} NOT AVAILABLE in {device_list}; looking again every '
                               f'{RETRY_INTERVAL:.0f} s')
            self._missing = True
            return False
        self._missing = False

        self._set_orientation()
        self.pipeline = dai.Pipeline()
        self._setup_pipeline(self.pipeline)
        self._log_frame_geometry()
        if self.clips is not None:
            self._log_unstaged_sensor()

        try:
            self.device = dai.Device(self.pipeline, dai.DeviceInfo(self.device_id))
        except Exception as e:
            logger.error(f'{self.device_id} could not open: {e}')
            self.pipeline = None
            return False

        lights: list[str] = set_fields(self.settings.ir_lights) if self.clips is None else []
        if lights and not has_ir_lights(self.device):
            logger.error(f'OAK-D {self.device_id}: ir_lights {", ".join(lights)} set on a device without IR lights; '
                         f'set them back to their defaults. Not opened')
            self._close()
            return False

        self._setup_queues()

        logger.info(f'{self.device_id} OPEN')
        self._read_link()
        log_connected_sensors(self.device, self.device_id)
        self._read_mount_calibration()
        self.running = True
        return True

    def _close(self) -> None:
        self.running = False
        self.pipeline = None
        readings: RigCameraReadings = self.settings.readings       # they update on a message, and none come now
        readings.cpu = readings.memory = readings.temperature = 0.0
        readings.link = ''
        if self.device is None:
            return
        self.clip_input = None
        if self.control is not None:
            self.control.close()
            self.control = None
        if self.ir_lights is not None:
            self.ir_lights.close()
            self.ir_lights = None
        self.device.close()
        self.device = None
        for queue in self.queues:
            queue.close()
        self.queues.clear()
        logger.info(f'{self.device_id} CLOSED')

    def _read_link(self) -> None:
        """The USB speed the device opened at, into the readings."""
        assert self.device is not None
        try:
            self.settings.readings.link = f'USB {self.device.getUsbSpeed().name}'
        except Exception as exc:                    # never let diagnostics break an open
            logger.debug(f'{self.device_id} could not read its USB speed: {exc}')

    def _setup_pipeline(self, pipeline: dai.Pipeline) -> None:
        build_pipeline(pipeline, self.model_path, self.fps, self.color, self.square, self.model_chain, self.resolution,
                       self.mount, frame_height=self.frame_height, clips=self.clips is not None,
                       warp=self.on_device and self.raw_frames)

    def _setup_queues(self) -> None:
        """The device's queues: the frames and tracklets every camera has; with clips the clip input, without the IMU
        (it would report a box on a bench) and the sensor controls (there is no sensor); else the IMU and the sensor
        controls."""
        assert self.device is not None
        self._setup_frame_queues()
        if self.clips is not None:
            clips: dai.DataInputQueue = self.device.getInputQueue(name=CLIPS_STREAM, maxSize=CLIP_QUEUE_SIZE, blocking=False)  # pyright: ignore[reportCallIssue]
            self.queues.append(clips)
            expected: tuple[int, int] = self.src_size if self.raw_clips else self.out_size
            self.clip_input = ClipInput(clips, self.color, expected, self.cam_id)
            return
        self._setup_imu_queue()
        control: dai.DataInputQueue = self.device.getInputQueue(CONTROL_STREAM)
        self.queues.append(control)
        self.control = ColorSensorControl(self.settings.sensor, self.settings.color_sensor, control) if self.color \
            else SensorControl(self.settings.sensor, control)
        src_w, src_h = self.src_size
        to_sensor = (frame_to_sensor(self.src_size, self.out_size, src_w, self.mount) if self.on_device
                     else lambda x, y: (x * src_w, y * src_h))         # at HOST the frame is the sensor's
        self.control.place_exposure_region(to_sensor, self.src_size)
        self.ir_lights = IrLightControl(self.settings.ir_lights, self.device)

    def _setup_frame_queues(self) -> None:
        assert self.device is not None
        video: dai.DataOutputQueue = self.device.getOutputQueue(name=VIDEO_STREAM, maxSize=1, blocking=False)  # pyright: ignore[reportCallIssue]
        video.addCallback(self._video_callback)
        self.queues.append(video)
        system: dai.DataOutputQueue = self.device.getOutputQueue(name=SYSTEM_STREAM, maxSize=1, blocking=False)  # pyright: ignore[reportCallIssue]
        system.addCallback(self._system_callback)
        self.queues.append(system)
        if self.model_chain == ModelChain.DETECTOR:
            tracklets: dai.DataOutputQueue = self.device.getOutputQueue(name=TRACKLETS_STREAM, maxSize=1, blocking=False)  # pyright: ignore[reportCallIssue]
            tracklets.addCallback(self._tracker_callback)
            self.queues.append(tracklets)

    def _setup_imu_queue(self) -> None:
        """Subscribe to the IMU, if the board has one. Board revisions differ, so absence is
        normal and leaves `tilt_measured` / `roll_measured` at NaN."""
        assert self.device is not None
        try:
            sensor: str = self.device.getConnectedIMU()
        except Exception as exc:
            logger.debug(f'{self.device_id} could not query the IMU: {exc}')
            return
        if not sensor or sensor.upper() == 'NONE':
            logger.info(f'{self.device_id} has no IMU — mount orientation will not be measured')
            return
        try:
            imu: dai.DataOutputQueue = self.device.getOutputQueue(name=IMU_STREAM, maxSize=1, blocking=False)  # pyright: ignore[reportCallIssue]
            imu.addCallback(self._imu_callback)
            self.queues.append(imu)
            logger.debug(f'{self.device_id} IMU {sensor} reporting mount orientation')
        except Exception as exc:
            logger.debug(f'{self.device_id} no IMU stream: {exc}')

    def _set_orientation(self) -> None:
        """The tilt and roll the warp undoes, for this open: on the device the calibration Straighten wrote, the roll
        less `roll_offset` and the mount (`calibrated_orientation`); at HOST `view_tilt` and roll 0 until the IMU reads
        (`_follow_imu`); with raw clips (`raw_clips`), the reading of the recording's first frame. Into the readings as
        what the straight image is corrected for. With `tilt_correction` off, `view_tilt` and roll 0, nothing
        corrected. At HOST the frames carry the reprojection and the mirror, where they are raw."""
        self._set_tilt()
        straightened_on_host: bool = not self.on_device and self.raw_frames
        self._reprojection = self._host_reprojection() if straightened_on_host else None
        self.mirror_on_host = straightened_on_host and self.mount.mirror

    def _host_reprojection(self) -> Reprojection:
        return warp_reprojection_of(self.src_size, self.out_size, self.src_size[0], self.mount)

    def _set_tilt(self) -> None:
        if self.clips is not None:
            self._set_clip_orientation()
            return
        if not self.tilt_correction:
            logger.info(f'{self.device_id} tilt correction off: warp at view tilt {self.mount.view_tilt:+.2f}, roll 0')
            self.mount = replace(self.mount, tilt=self.mount.view_tilt, roll=0.0)
            self.settings.readings.tilt_corrected = self.settings.readings.roll_corrected = math.nan
            return
        if not self.on_device:
            logger.info(f'{self.device_id} straightened on the PC: at view tilt {self.mount.view_tilt:+.2f}, roll 0 '
                        f'until the IMU reads')
            self.mount = replace(self.mount, tilt=self.mount.view_tilt, roll=0.0)
            self.settings.readings.tilt_corrected = self.settings.readings.roll_corrected = math.nan
            return
        tilt, roll = calibrated_orientation(self.settings.tilt_calibrated, self.settings.roll_calibrated,
                                            self.settings.readings.roll_offset, self.mount.mount)
        logger.info(f'{self.device_id} warp from its calibration: tilt {tilt:+.2f}, roll {roll:+.2f}')
        self.mount = replace(self.mount, tilt=tilt, roll=roll)
        self.settings.readings.tilt_corrected = tilt
        self.settings.readings.roll_corrected = roll

    def _set_clip_orientation(self) -> None:
        """The tilt and roll a raw clip's warp undoes: its first frame's recorded reading, the roll less the mount;
        without one `view_tilt` and roll 0."""
        info: ClipInfo | None = self.clip_info
        readings: FrameReadings | None = info.readings if info is not None else None
        tilt, roll = self.mount.view_tilt, 0.0
        if self.raw_clips and readings is not None and not math.isnan(readings.tilt):
            tilt, roll = readings.tilt, correction_roll(readings.roll, self.mount.mount)
            logger.info(f"{self.device_id} raw clips warped from the recording's IMU reading: tilt {tilt:+.2f}, roll {roll:+.2f}")
        elif self.raw_clips:
            logger.info(f'{self.device_id} no IMU reading recorded: raw clips warped at view tilt {tilt:+.2f}, roll 0')
        self.mount = replace(self.mount, tilt=tilt, roll=roll)
        self.settings.readings.tilt_corrected = tilt
        self.settings.readings.roll_corrected = roll

    def _on_straighten(self, value=None) -> None:
        """Straighten pressed, on the panel's thread: the camera's thread calibrates (`_calibrate`)."""
        self._straighten.set()
        self._wake.set()

    def _calibrate(self) -> bool:
        """Straighten, on the camera's thread: the IMU's raw reading into the calibration, for the reopen that
        follows; False, logged, where there is nothing to calibrate."""
        if self.clips is not None:
            logger.info(f'{self.device_id} Straighten does nothing on clips')
            return False
        if not self.tilt_correction:
            logger.info(f'{self.device_id} Straighten does nothing with tilt_correction off')
            return False
        if not self.on_device:
            logger.info(f'{self.device_id} Straighten does nothing: straightened on the PC (HOST), as the IMU reads')
            return False
        tilt, roll = self.mount_readout.tilt, self.mount_readout.roll
        if math.isnan(tilt) or math.isnan(roll):
            logger.warning(f'{self.device_id} Straighten: no IMU reading, nothing calibrated')
            return False
        self.settings.tilt_calibrated = tilt
        self.settings.roll_calibrated = roll
        logger.info(f'{self.device_id} Straighten: calibrated at tilt {tilt:+.2f}, roll {roll:+.2f}; reopening')
        return True

    def _log_unstaged_sensor(self) -> None:
        """With clips the sensor's settings have no stage: those a person set, in one open line."""
        names: list[str] = [f'{group}.{name}' for group, settings in (('sensor', self.settings.sensor),
                                                                       ('color_sensor', self.settings.color_sensor),
                                                                       ('ir_lights', self.settings.ir_lights))
                            for name in set_fields(settings)]
        if names:
            logger.info(f'{self.device_id} plays clips: {", ".join(names)} set, without a sensor to take them')

    def _log_frame_geometry(self) -> None:
        """Log at each open the window this camera's warp delivers and the rows the sensor covers."""
        src: tuple[int, int] = mode_size(self.color, self.resolution)
        out: tuple[int, int] = frame_size(self.color, self.resolution, self.square, self.frame_height)
        logger.info(f'{self.device_id} {frame_summary(src, out, self.mount)}')

    def _read_mount_calibration(self) -> None:
        """One-shot at open: what this unit says about its own lens and its IMU's orientation."""
        assert self.device is not None
        socket = dai.CameraBoardSocket.CAM_A if self.color else dai.CameraBoardSocket.CAM_B
        src: tuple[int, int] = mode_size(self.color, self.resolution)
        lens = read_lens_calibration(self.device, socket, src, self.device_id)
        if lens is not None:
            logger.debug(f'{self.device_id} {lens_report(self.settings.readings, lens, src, self.mount)}')
        self.mount_readout.imu_rotation = imu_rotation_to_camera(self.device, socket, self.device_id)

    # ── The device's callbacks: the hand-over to the contract ──────────

    def _clip_callback(self, clip: ClipFrame) -> None:
        """The player's clip frame of this camera, to the open device's clip input; nothing while it is closed. Only
        the video frames: another kind (depth) would be another input."""
        clip_input: ClipInput | None = self.clip_input
        if not self.running or clip_input is None or clip.cam_id != self.cam_id or clip.kind != FrameType.VIDEO:
            return
        clip_input.send(clip)

    def _info_callback(self, info: ClipInfo) -> None:
        """The recording's clip info, on the player's thread, before its first frame: the first open waits for it."""
        if info.cam_id != self.cam_id:
            return
        self.clip_info = info
        self._wake.set()

    def _video_callback(self, msg: dai.ImgFrame) -> None:
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg)
        readings: RigCameraReadings = self.settings.readings
        self.video_fps.processed()
        readings.video_fps = self.video_fps.get_rate_average()
        readings.video_min_fps = self.video_fps.get_rate_minimum()
        readings.video_latency = smoothed_latency(readings.video_latency, msg)
        clip_input: ClipInput | None = self.clip_input
        if clip_input is not None:
            readings.dropped_clips += clip_input.returned.count(msg.getSequenceNum())
        if self.control is not None:
            self.control.readback(msg)
        frame_readings = FrameReadings(readings.tilt_measured, readings.roll_measured,
                                       int(msg.getExposureTime().total_seconds() * 1000000), msg.getSensitivity())
        self._emit_frame(FrameType.VIDEO, msg.getCvFrame(), timestamp, arrival, frame_readings)

    def _tracker_callback(self, msg: dai.Tracklets) -> None:
        """The output queue's callback: the hand-over, where depthai's tracklets become the contract's, stamped with
        their capture (`capture_time`)."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg)
        self.tracklet_fps.processed()
        self.settings.readings.tracker_fps = self.tracklet_fps.get_rate_average()
        self.settings.readings.tracker_latency = smoothed_latency(self.settings.readings.tracker_latency, msg)
        tracklets: list[CameraTracklet] = [
            CameraTracklet(cam_id=self.cam_id, id=t.id, status=TRACKING_STATUS[t.status],
                           roi=Rect(t.roi.x, t.roi.y, t.roi.width, t.roi.height), age=t.age, timestamp=timestamp)
            for t in msg.tracklets]
        self.settings.readings.tracklets = len(tracklets)
        self._emit_tracklets(tracklets, timestamp, arrival)

    def _system_callback(self, msg: dai.SystemInformation) -> None:
        """The device's report of its load: the two Leon CPUs' average, the DDR memory in use, the chip's temperature."""
        readings: RigCameraReadings = self.settings.readings
        readings.cpu = (msg.leonCssCpuUsage.average + msg.leonMssCpuUsage.average) / 2.0 * 100.0
        readings.memory = msg.ddrMemoryUsage.used / msg.ddrMemoryUsage.total * 100.0
        readings.temperature = msg.chipTemperature.average

    def _imu_callback(self, msg) -> None:
        tilt: float | None = self.mount_readout.update(
            [(p.acceleroMeter.x, p.acceleroMeter.y, p.acceleroMeter.z) for p in msg.packets])
        if tilt is not None and self._reprojection is not None and self.tilt_correction:
            self._follow_imu(tilt, correction_roll(self.settings.readings.roll_measured, self.mount.mount))

    def _follow_imu(self, tilt: float, roll: float) -> None:
        """At HOST, a new reprojection when the IMU's tilt or roll moved `TILT_STEP`, the roll past the mount."""
        readings: RigCameraReadings = self.settings.readings
        if not math.isnan(readings.tilt_corrected) and not moved_a_step(tilt, roll, self.mount.tilt, self.mount.roll):
            return
        self.mount = replace(self.mount, tilt=tilt, roll=roll)
        self._reprojection = self._host_reprojection()
        readings.tilt_corrected = tilt
        readings.roll_corrected = roll

    def _emit_frame(self, kind: FrameType, image: ndarray, timestamp: float, arrival: float,
                    readings: FrameReadings | None = None) -> None:
        """The hand-over: the frame, with its capture time (`capture_time`), its arrival and its readings, goes to every
        callback; none after `stop()`."""
        if not self.running:
            return
        self._frame_callbacks(CameraFrame(cam_id=self.cam_id, kind=kind, image=image, timestamp=timestamp,
                                         reprojection=self._reprojection, mirror=self.mirror_on_host,
                                         readings=readings, arrival=arrival))

    def _emit_tracklets(self, tracklets: list[CameraTracklet], timestamp: float, arrival: float) -> None:
        if not self.running:
            return
        self._tracklet_callbacks(CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets,
                                                arrival=arrival))

    # ── CameraSource ───────────────────────────────────────────────────

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: TrackletCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)
