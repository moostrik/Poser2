"""One OAK-D camera on depthai 2 (https://oak-web.readthedocs.io/), as a `CameraSource`: on its sensor, or fed
recorded clips through its own pipeline."""

import logging
import math
import time
from dataclasses import replace
from threading import Thread, Event

import depthai as dai
from numpy import ndarray

from modules.recording import Capture

from .. import CameraParts, CameraSettings, CameraStatus, ImuReadout, ImuSettings, StreamMeter, CameraResolution, Projection, Reprojection, CameraFrame, CameraTracklet, CameraTracklets, FrameType, CameraFrameCallback, \
    CameraTrackletCallback, CameraTrackCodec, CameraTrackInfo, ClipSource, ImuReading, SensorReading, recorded_imu
from ..geometry import MountConfig, mode_size, frame_size, frame_summary, \
    correction_roll, require_resolution, moved_a_step, warp_reprojection_of, missing_lens_report
from ..oak_device import clock_offset, capture_time, sensor_reading, imu_rotation_to_camera, log_connected_sensors, \
    ColorControl, IrLightControl, IrLightSettings, has_ir_lights, CameraPersonDetectorSettings, accelerometer_samples, \
    camera_tracklet, system_readings
from modules.utils import Broadcast, DropWarning, Waker

from .calibration import read_lens_calibration, lens_report
from .clip_input import ClipInput
from .device import get_device_list
from .exposure_control import OakExposureControl
from .imu import IMU_BOARD_ROLL
from .models import ModelPipeline
from .pipeline import build_pipeline, VIDEO_STREAM, TRACKLETS_STREAM, IMU_STREAM, CONTROL_STREAM, CLIPS_STREAM, \
    SYSTEM_STREAM
from .settings import OakColorSensorSettings, OakDeviceSettings, OakReprojectionSettings, \
    OakSensorSettings, ReprojectionPlacement
from .straighten import device_warp_orientation, calibrate
from .warp_mesh import frame_to_sensor
from .warp_settings import WarpSettings

logger = logging.getLogger(__name__)

CLIP_QUEUE_SIZE: int = 1    # the host's clip queue; a send that finds it full drops the oldest
RETRY_INTERVAL: float = 1.0     # s between two tries to find and open the camera
DEVICE_CHECK: float = 0.5       # s between two looks at whether the open device is lost


class Camera(Thread):
    """A `CameraSource` on an OAK-D: its frames, warped on the device (CAMERA) or raw with the reprojection and mirror
    the PC straightens them by (PC), the tracklets of its detector and tracker, and its parts' readings and verdicts
    (its video, its IMU); with `clips`, the
    recording's frames go through the device in place of the sensor's, without its IMU and sensor controls."""

    def __init__(self, settings: CameraSettings, cam_id: int = 0, clips: ClipSource | None = None, *,
                 device: OakDeviceSettings, imu: ImuSettings, sensor: OakSensorSettings | OakColorSensorSettings,
                 ir_lights: IrLightSettings | None = None,
                 reprojection: OakReprojectionSettings, projection: Projection,
                 fov: float | None = None, view_tilt: float = 0.0, square: bool = False,
                 warp: WarpSettings | None = None,
                 model_pipeline: ModelPipeline = ModelPipeline.OFF,
                 detector: CameraPersonDetectorSettings | None = None) -> None:
        """`settings`: the camera's status, written into it, and the rate it is asked for. `device`: the OAK-D to
        open, and its load and link written into it. `imu`: its IMU's readings and zero offset. `sensor`: the sensor
        that gives the video, its mode and its exposure, live; its class says which: an `OakColorSensorSettings` the
        color one, with its color, else the mono one. `ir_lights`: the device's IR lights; None, the camera leaves
        them as they are.
        `reprojection`: how its frame is straightened, read at construction.
        `projection`: the straight image's, the app's; `fov`: the strip (°) a CYLINDRICAL frame spans, quoted for the
        full sensor width, and `view_tilt` (°) where it looks, which a PERSPECTIVE frame does not use; `square`: a
        square frame, with the detector made for it, else a wide one.
        `warp`: the app's device warp calibration and Straighten, at CAMERA; None, the warp at 0 and 0 with no Straighten.
        `model_pipeline`: the models that run on the camera, its detector with the thresholds of `detector`, read at
        each open."""
        if projection == Projection.CYLINDRICAL and fov is None:
            raise ValueError('the OAK-D: a CYLINDRICAL frame takes the strip width it spans (fov), which this app has '
                             'not handed')
        if model_pipeline != ModelPipeline.OFF and detector is None:
            raise ValueError(f'the OAK-D: model_pipeline {model_pipeline.name} takes the thresholds of a detector, which this '
                             f'app has not')
        super().__init__()
        self.stop_event = Event()
        self.running: bool = False
        self.cam_id: int = cam_id

        # SETTINGS (reactive)
        self.settings: CameraSettings = settings
        self.imu_settings: ImuSettings = imu
        self.ir_light_settings: IrLightSettings | None = ir_lights
        self.device_settings: OakDeviceSettings = device

        # FIXED SETTINGS (read from INIT fields once)
        self.device_id: str =           device.device_id
        self.requested_fps: float =     settings.requested_fps
        self.square: bool =             square
        self.sensor: OakSensorSettings | OakColorSensorSettings = sensor
        self.color: bool =              isinstance(sensor, OakColorSensorSettings)
        self.model_pipeline: ModelPipeline =  model_pipeline
        self.resolution: CameraResolution = sensor.resolution
        self.tilt_correction: bool =    reprojection.tilt_correction
        self.warp: WarpSettings | None = warp
        self.detector: CameraPersonDetectorSettings | None = detector
        self.clips: ClipSource | None = clips
        self.clip_info: CameraTrackInfo | None = None   # with clips, the recording's, before the first open
        self.clip_imu: ImuReading | None = None         # and its first capture's IMU reading
        self.clip_codec: CameraTrackCodec = CameraTrackCodec(depth=False)     # decodes a capture's color
        self._wake: Waker = Waker()                 # set by `stop()`, by the clip info and by Straighten
        self._straighten: Event = Event()           # Straighten pressed, for the camera's thread
        self._missing: bool = False                 # the device was not found at the last try
        self._clock_offset: float = clock_offset()  # perf_counter less depthai's clock, read anew at each open

        self.on_device: bool =          reprojection.reprojection_placement == ReprojectionPlacement.CAMERA
        require_resolution(self.color, self.resolution, f'OAK-D {self.device_id}')

        # The tilt and roll the warp undoes are set at each open (`_set_orientation`); `_corrected` says whether they
        # are a correction, which the mount check measures against, or `view_tilt` and roll 0.
        self.mount_config: MountConfig = MountConfig(
            rotation=int(reprojection.rotation),
            mirror=reprojection.mirror,
            fov=fov if fov is not None else 0.0,
            projection=projection,
            view_tilt=view_tilt,
            tilt=view_tilt,
        )
        self._corrected: bool = False
        self.frame_height: int = reprojection.frame_height
        self.src_size: tuple[int, int] = mode_size(self.resolution)
        self.out_size: tuple[int, int] = frame_size(self.resolution, self.square, self.frame_height)
        # At PC: the reprojection and mirror the PC straightens the frames by, made at each open and as the IMU moves
        self._reprojection: Reprojection | None = None
        self.mirror_on_pc: bool = False

        # DEVICE — its pipeline is built in `_open`, its queues in `_setup_queues`; all are closed with it.
        self.pipeline: dai.Pipeline | None = None
        self.device: dai.Device | None = None
        self.queues: list[dai.DataOutputQueue | dai.DataInputQueue] = []
        self.exposure_control: OakExposureControl | None = None
        self.color_control: ColorControl | None = None  # a color sensor's
        self.ir_lights: IrLightControl | None = None
        self.clip_input: ClipInput | None = None       # the open device's clip queue, with clips

        # PARTS — each its own readings' writer
        self.video: StreamMeter = StreamMeter(sensor, 'video')
        self.imu: ImuReadout = ImuReadout(imu, IMU_BOARD_ROLL)
        self.parts: CameraParts = CameraParts(settings, self.video, imu=self.imu, name=f'camera {cam_id}')
        self.clip_drops: DropWarning = DropWarning(f'Camera {cam_id}', 'clips')

        # CALLBACKS (run in registration order)
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='OAK-D frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='OAK-D tracklets')

    @property
    def connected(self) -> bool:
        return self.device is not None

    @property
    def raw_frames(self) -> bool:
        """The frames come raw off the sensor or a raw clip, not straightened by a recording's camera."""
        return self.clips is None or self.raw_clips

    @property
    def raw_clips(self) -> bool:
        """The recording's frames are not straight (`ChunkInfo.straightened` False), so the device warps them."""
        return self.clip_info is not None and self.clip_info.straightened is False

    @property
    def straightened(self) -> bool:
        """The frames, and what its detector finds in them, are straight: by the warp, or at their recording."""
        return self.on_device or not self.raw_frames

    def start(self) -> None:
        if self.clips is not None:
            self.clips.add_capture_callback(self._capture_callback)      # once: the player has no way to take it back
            self.clips.add_info_callback(self._info_callback)
        if self.warp is not None:
            self.warp.bind(WarpSettings.straighten, self._on_straighten)
        super().start()

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self._wake.set()

    def run(self) -> None:
        # The thread opens and starts over when the camera was not there, its open failed, it was lost, or a
        # Straighten reopens it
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
            if not reopen and not self.stop_event.is_set():     # the stop's wake may be taken already
                self._wake.wait(time.perf_counter() + RETRY_INTERVAL)
        if self.warp is not None:
            self.warp.unbind(WarpSettings.straighten, self._on_straighten)
        self._frame_callbacks.clear()
        self._tracklet_callbacks.clear()
        self._wake.close()

    def _wait_open(self) -> bool:
        """While the device is open: until a stop, False, or until the device is lost (`isClosed`, depthai 2's one
        sign of it) or a Straighten calibrates the warp anew, True."""
        while True:
            self._wake.wait(time.perf_counter() + DEVICE_CHECK)
            if self.stop_event.is_set():
                return False
            device: dai.Device | None = self.device
            if device is not None and device.isClosed():
                logger.warning(f'{self.device_id} lost, opening the camera again')
                return True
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

        try:                                        # the device first: its calibration shapes the warp
            self._clock_offset = clock_offset()
            self.device = dai.Device(dai.DeviceInfo(self.device_id))
        except Exception as e:
            logger.error(f'{self.device_id} could not open: {e}')
            return False
        self._read_mount_calibration()

        self._set_orientation()
        self.pipeline = dai.Pipeline()
        self._setup_pipeline(self.pipeline)
        self._log_frame_geometry()
        self.device.startPipeline(self.pipeline)
        self._setup_queues()

        logger.info(f'{self.device_id} OPEN')
        self._read_link()
        log_connected_sensors(self.device, self.device_id)
        self.running = self.settings.running = True
        return True

    def _close(self) -> None:
        self.running = self.settings.running = False
        self.pipeline = None
        device: OakDeviceSettings = self.device_settings    # they update on a message, and none come now
        device.cpu = device.memory = device.temperature = 0.0
        device.link_used = ''
        self.video.reset()                                  # it updates on a frame, and none come now
        if self.device is None:
            return
        self.clip_input = None
        if self.exposure_control is not None:
            self.exposure_control.close()
            self.exposure_control = None
        if self.color_control is not None:
            self.color_control.close()
            self.color_control = None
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
        """The USB speed the device opened at, into the device's settings."""
        assert self.device is not None
        try:
            self.device_settings.link_used = f'USB {self.device.getUsbSpeed().name}'
        except Exception as exc:                    # never let diagnostics break an open
            logger.debug(f'{self.device_id} could not read its USB speed: {exc}')

    def _setup_pipeline(self, pipeline: dai.Pipeline) -> None:
        build_pipeline(pipeline, self.requested_fps, self.color, self.square, self.model_pipeline, self.resolution,
                       self.mount_config, frame_height=self.frame_height, clips=self.clips is not None,
                       warp=self.on_device and self.raw_frames, detector=self.detector)

    def _setup_queues(self) -> None:
        """The device's queues: the frames and tracklets every camera has; with clips the clip input, without the IMU
        and the sensor controls; else the IMU and the sensor controls."""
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
        src_w, src_h = self.src_size
        to_sensor = (frame_to_sensor(self.src_size, self.out_size, src_w, self.mount_config) if self.on_device
                     else lambda x, y: (x * src_w, y * src_h))         # at PC the frame is the sensor's
        sensor: OakSensorSettings | OakColorSensorSettings = self.sensor
        self.exposure_control = OakExposureControl(sensor.exposure, control, to_sensor, self.src_size)
        if isinstance(sensor, OakColorSensorSettings):
            self.color_control = ColorControl(sensor.color, control)
        if self.ir_light_settings is not None and has_ir_lights(self.device):     # a device without them has no IR stage
            self.ir_lights = IrLightControl(self.ir_light_settings, self.device)

    def _setup_frame_queues(self) -> None:
        assert self.device is not None
        video: dai.DataOutputQueue = self.device.getOutputQueue(name=VIDEO_STREAM, maxSize=1, blocking=False)  # pyright: ignore[reportCallIssue]
        video.addCallback(self._video_callback)
        self.queues.append(video)
        system: dai.DataOutputQueue = self.device.getOutputQueue(name=SYSTEM_STREAM, maxSize=1, blocking=False)  # pyright: ignore[reportCallIssue]
        system.addCallback(self._system_callback)
        self.queues.append(system)
        if self.model_pipeline == ModelPipeline.PERSONS:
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
        """The tilt and roll the warp undoes, for this open: on the device the calibration Straighten wrote less the
        IMU's zero offset, the roll less the rotation too (`calibrated_orientation`); at PC `view_tilt` and roll 0 until
        the IMU reads (`_follow_imu`); with raw clips (`raw_clips`), the reading of the recording's first frame. With
        `tilt_correction` off, `view_tilt` and roll 0, which correct for nothing. At PC the frames carry the
        reprojection and the mirror, where they are raw."""
        self._set_tilt()
        straightened_on_pc: bool = not self.on_device and self.raw_frames
        self._reprojection = self._pc_reprojection() if straightened_on_pc else None
        self.mirror_on_pc = straightened_on_pc and self.mount_config.mirror

    def _pc_reprojection(self) -> Reprojection:
        return warp_reprojection_of(self.src_size, self.out_size, self.src_size[0], self.mount_config)

    def _set_tilt(self) -> None:
        if self.clips is not None:
            self._set_clip_orientation()
            return
        if self.tilt_correction and not self.on_device:
            logger.info(f'{self.device_id} straightened on the PC: at view tilt {self.mount_config.view_tilt:+.2f}, roll 0 '
                        f'until the IMU reads')
            self.mount_config = replace(self.mount_config, tilt=self.mount_config.view_tilt, roll=0.0)
            self._corrected = False
            return
        self.mount_config = device_warp_orientation(self.tilt_correction, self.warp, self.imu_settings, self.mount_config, self.device_id)
        self._corrected = self.tilt_correction

    def _set_clip_orientation(self) -> None:
        """The tilt and roll a raw clip's warp undoes: its first frame's recorded reading, the roll less the rotation;
        without one `view_tilt` and roll 0."""
        imu: ImuReading | None = self.clip_imu
        tilt, roll = self.mount_config.view_tilt, 0.0
        if self.raw_clips and imu is not None and not math.isnan(imu.tilt):
            tilt, roll = imu.tilt, correction_roll(imu.roll, self.mount_config.rotation)
            logger.info(f"{self.device_id} raw clips warped from the recording's IMU reading: tilt {tilt:+.2f}, roll {roll:+.2f}")
        elif self.raw_clips:
            logger.info(f'{self.device_id} no IMU reading recorded: raw clips warped at view tilt {tilt:+.2f}, roll 0')
        self.mount_config = replace(self.mount_config, tilt=tilt, roll=roll)
        self._corrected = True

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
        if not self.on_device:
            logger.info(f'{self.device_id} Straighten does nothing at PC, where the frames follow the IMU')
            return False
        if not self.tilt_correction:
            logger.info(f'{self.device_id} Straighten does nothing with tilt_correction off')
            return False
        assert self.warp is not None                # Straighten is bound only with the warp's group
        return calibrate(self.warp, self.imu, self.device_id)

    def _log_frame_geometry(self) -> None:
        """Log at each open the window this camera's warp delivers and the rows the sensor covers."""
        logger.info(f'{self.device_id} {frame_summary(self.src_size, self.out_size, self.mount_config)}')

    def _read_mount_calibration(self) -> None:
        """At each open, before the pipeline is built: this unit's own lens, which its warp is built from (a raw clip's
        too), and its IMU's orientation."""
        assert self.device is not None
        socket = dai.CameraBoardSocket.CAM_A if self.color else dai.CameraBoardSocket.CAM_B
        lens = read_lens_calibration(self.device, socket, self.src_size, self.device_id)
        if lens is not None:
            logger.info(f'{self.device_id} {lens_report(lens, self.src_size)}')
        self.mount_config = replace(self.mount_config, lens=lens)
        missing: str | None = missing_lens_report(self.mount_config)
        if missing is not None:
            logger.error(f'{self.device_id} {missing}')
        self.imu.imu_rotation = imu_rotation_to_camera(self.device, socket, self.device_id)

    # ── The device's callbacks: the hand-over to the contract ──────────

    def _capture_callback(self, capture: Capture) -> None:
        """The player's capture of this camera, its color to the open device's clip input; nothing while it is closed.
        Only the color: another kind (depth) would be another input."""
        clip_input: ClipInput | None = self.clip_input
        if not self.running or clip_input is None or capture.cam_id != self.cam_id:
            return
        for frame in self.clip_codec.decode(capture):
            if frame.kind == FrameType.VIDEO:
                clip_input.send(frame)

    def _info_callback(self, capture: Capture) -> None:
        """The recording's first capture of this camera, on the player's thread, before it goes out: its camera info
        and IMU reading; the first open waits for them."""
        if capture.cam_id != self.cam_id:
            return
        self.clip_info = CameraTrackInfo.of(capture.headers)
        self.clip_imu = recorded_imu(capture)
        self._wake.set()

    def _video_callback(self, msg: dai.ImgFrame) -> None:
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        self.video.add(arrival, timestamp)
        clip_input: ClipInput | None = self.clip_input
        if clip_input is not None:
            self.clip_drops.add(clip_input.returned.count(msg.getSequenceNum()))
            self.clip_drops.warn(arrival)
        if self.exposure_control is not None:
            self.exposure_control.readback(msg)
        if self.color_control is not None:
            self.color_control.readback(msg)
        self._emit_frame(FrameType.VIDEO, msg.getCvFrame(), timestamp, arrival, ImuReading(*self.imu.measured), sensor_reading(msg))

    def _tracker_callback(self, msg: dai.Tracklets) -> None:
        """The output queue's callback: the hand-over, where depthai's tracklets become the contract's, stamped with
        their capture (`capture_time`)."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        tracklets: list[CameraTracklet] = [camera_tracklet(t, self.cam_id, timestamp) for t in msg.tracklets]
        self._emit_tracklets(tracklets, timestamp, arrival)

    def _system_callback(self, msg: dai.SystemInformation) -> None:
        """The device's report of its load: the two Leon CPUs' average, the DDR memory in use, the chip's temperature."""
        device: OakDeviceSettings = self.device_settings
        device.cpu = (msg.leonCssCpuUsage.average + msg.leonMssCpuUsage.average) / 2.0 * 100.0
        device.memory, device.temperature = system_readings(msg)

    def _imu_callback(self, msg) -> None:
        imu: ImuSettings = self.imu_settings
        if self.imu.update(accelerometer_samples(msg), (imu.zero_tilt, imu.zero_roll)) and self._reprojection is not None and self.tilt_correction:
            tilt, roll = self.imu.measured
            self._follow_imu(tilt, correction_roll(roll, self.mount_config.rotation))

    def _follow_imu(self, tilt: float, roll: float) -> None:
        """At PC, a new reprojection when the IMU's tilt or roll moved `TILT_STEP`, the roll past the rotation."""
        if self._corrected and not moved_a_step(tilt, roll, self.mount_config.tilt, self.mount_config.roll):
            return
        self.mount_config = replace(self.mount_config, tilt=tilt, roll=roll)
        self._corrected = True
        self._reprojection = self._pc_reprojection()

    def _check_mount(self) -> None:
        """The IMU's mount check against what the warp corrects for (`mount_config`)."""
        if not self._corrected:
            self.imu.uncorrected()
            return
        mount: MountConfig = self.mount_config
        self.imu.check(mount.rotation, mount.tilt, mount.roll)

    def _emit_frame(self, kind: FrameType, image: ndarray, timestamp: float, arrival: float,
                    imu: ImuReading | None = None, sensor: SensorReading | None = None) -> None:
        """The hand-over: the frame, with its capture time (`capture_time`), its arrival and its IMU's and sensor's
        readings, goes to every callback; none after `stop()`."""
        if not self.running:
            return
        self._frame_callbacks(CameraFrame(cam_id=self.cam_id, kind=kind, image=image, timestamp=timestamp,
                                         reprojection=self._reprojection, mirror=self.mirror_on_pc,
                                         imu=imu, sensor=sensor, arrival=arrival,
                                         straightened=self.straightened))

    def _emit_tracklets(self, tracklets: list[CameraTracklet], timestamp: float, arrival: float) -> None:
        if not self.running:
            return
        self._tracklet_callbacks(CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets,
                                                arrival=arrival, straightened=self.straightened))

    # ── CameraSource ───────────────────────────────────────────────────

    def update(self, now: float) -> None:
        """The parts' readings and verdicts at `now` (perf_counter), and the camera's from them, on the app's tick: the
        video against `requested_fps`, the IMU against the correction."""
        self.video.update(now, self.requested_fps)
        self._check_mount()
        self.parts.update(self.running)

    def status(self) -> CameraStatus:
        return self.parts.status

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)
