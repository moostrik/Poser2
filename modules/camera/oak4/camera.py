"""One OAK4 camera on depthai 3 (https://docs.luxonis.com/software-v3/depthai), as a `CameraSource`: its frames,
its depth, the tracklets of the pipeline its app writes (`CameraPipeline`), and its parts' readings and verdicts
(OAK4.md); on its sensor, or fed a recording's clips through its own pipeline."""

import logging
import math
import time
from threading import Event, Thread

import depthai as dai
from numpy import ndarray

from .. import TrackletDict, CameraParts, CameraSettings, CameraStatus, ImuReadout, ImuSettings, StreamMeter, CameraResolution, CameraFrame, DepthAlignment, ImuReading, SensorReading, CameraTracklet, CameraTracklets, FrameType, CameraFrameCallback, \
    CameraTrackletCallback, TiltCorrection, Projection, Reprojection, CameraTrackInfo, ClipSource
from ..geometry import rectilinear_field
from ..oak_device import clock_offset, capture_time, sensor_reading, imu_rotation_to_camera, log_connected_sensors, ColorControl, \
    IrLightControl, IrLightSettings, has_ir_lights, accelerometer_samples, add_system_logger
from modules.utils import Broadcast, DropWarning, Waker

from .calibration import read_frame_lens
from .camera_pipeline import CameraPipeline
from .clip_input import ClipFeed, SentClip
from .color_warp import ColorWarpNodes, Warp, add_color_warp, warp_config
from .device import get_device_list, find_device, link_name, link_resolution, log_platform, CameraLink
from .imu import IMU_BOARD_ROLL
from .messages import output_queue, packed_nv12
from .sensor import SENSOR_SOCKET, direct_size
from .pipeline import add_camera, add_clips, add_imu, add_warped_clips, check_projection
from .depth_frames import DepthFrames
from .device_readout import Oak4DeviceReadout
from .exposure_control import Oak4ExposureControl
from .settings import DepthSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings

logger = logging.getLogger(__name__)

CLIP_QUEUE_SIZE: int = 1    # the host's clip queue; a send that finds it full drops the oldest
RETRY_INTERVAL: float = 1.0     # s between two tries to find and open the camera


class Camera(Thread):
    """A `CameraSource` on an OAK4: its frames, its depth, the tracklets of its app's pipeline, and its parts' readings
    and verdicts (its video, its depth, its IMU); with
    `clips`, the recording's frames go through the device in place of the sensor's, without its IMU and its sensor, IR
    and depth controls; its Neural Depth runs on its own mono images as it does live and its result is dropped, and the
    recording's depth goes out beside the frames."""

    def __init__(self, settings: CameraSettings, cam_id: int = 0, *, device: Oak4DeviceSettings, imu: ImuSettings,
                 sensor: Oak4SensorSettings, reprojection: Oak4ReprojectionSettings,
                 depth: DepthSettings | None = None,
                 ir_lights: IrLightSettings | None = None, clips: ClipSource | None = None,
                 pipeline: CameraPipeline | None = None, projection: Projection = Projection.PERSPECTIVE) -> None:
        """`settings`: the camera's status, written into it, and the rate it is asked for. `device`: the OAK4 to open
        and the link to reach it on, and its load and link written into it. `imu`: its IMU's readings and zero offset.
        `sensor`:
        its color sensor, the size it delivers on each link, its exposure and its color, live.
        `reprojection`: how its color frame is straightened, read at construction. `depth`: the camera delivers depth, from the Neural Depth stage of its `pipeline` or with `clips` the
        recording's, by the live filters of `depth`; None, no depth. `ir_lights`: the device's IR lights, which light
        the mono cameras for depth; None, the camera leaves them as they are.
        `pipeline`: the stages its app runs on the camera (`CameraPipeline`), on its straightened copy of the color
        frame; None, the camera runs no models. `projection`: the straight image's, the app's; a CYLINDRICAL one only
        without a `pipeline`."""
        if pipeline is not None:
            check_projection(projection)
        self.camera_pipeline: CameraPipeline | None = pipeline
        super().__init__()
        self.stop_event = Event()
        self._wake: Waker = Waker()                 # the thread's waits: set by the clip info, a lost device and `stop()`
        self._lost: Event = Event()                 # depthai reported the open device lost; cleared at each open
        self.running: bool = False
        self._problem: str = ''             # why there are no frames, as logged; '' while they come
        self._clock_offset: float = clock_offset()  # perf_counter less depthai's clock, read anew at each open

        self.cam_id: int = cam_id

        # SETTINGS (reactive)
        self.settings: CameraSettings = settings
        self.imu_settings: ImuSettings = imu

        # FIXED SETTINGS (read from INIT fields once)
        self.device_id: str =           device.device_id
        self.link: CameraLink =         device.link
        self.requested_fps: float =     settings.requested_fps
        self.ir_light_settings: IrLightSettings | None = ir_lights

        self.feed: ClipFeed | None = None           # with clips, made below with the camera's drops and depth
        self.sensor: Oak4SensorSettings = sensor
        self.resolution: CameraResolution = sensor.resolution       # until `_take_link` knows the link
        self.frame_size: tuple[int, int] = (0, 0)
        self._set_resolution(sensor.resolution)
        # DROPS — the camera's own, each what of it
        stage: str = f'Camera {cam_id}'
        self.clip_drops: DropWarning = DropWarning(stage, 'clips')
        self.depth_drops: DropWarning = DropWarning(stage, 'depth')

        # DEVICE — its pipeline and queues are made in `_open` and closed with it.
        self.device: dai.Device | None = None
        self.pipeline: dai.Pipeline | None = None
        self.queues: list[dai.MessageQueue] = []
        self.exposure_control: Oak4ExposureControl | None = None
        self.color_control: ColorControl | None = None
        self.ir_lights: IrLightControl | None = None
        # PARTS — each its own readings' writer
        self.video: StreamMeter = StreamMeter(sensor, 'video')
        depth_meter: StreamMeter | None = StreamMeter(depth, 'depth') if depth is not None else None
        self.imu: ImuReadout = ImuReadout(imu, IMU_BOARD_ROLL)
        self.device_readout: Oak4DeviceReadout = Oak4DeviceReadout(device)
        self.parts: CameraParts = CameraParts(settings, self.video, depth_meter, self.imu, self.device_readout,
                                              f'camera {cam_id}')
        self.depth: DepthFrames | None = (DepthFrames(depth, depth_meter, self.depth_drops, self.device_id,
                                                      self._emit_depth)
                                          if depth is not None and depth_meter is not None else None)
        # The recording fed in place of the sensor's frames, with clips
        self.feed = (ClipFeed(clips, self, cam_id, self.depth is not None, self.clip_drops,
                                               self.depth_drops)
                                      if clips is not None else None)
        self._warp_queue: dai.InputQueue | None = None          # the open device's color warp, live
        self._warped_by: Reprojection | None = None             # the reprojection it was last sent
        # The mirror of the color frames, or the recording's: left to the frame's flag, and the color warp's in the models'
        # copy (`warps`)
        self.mirror: bool = reprojection.mirror

        # CALLBACKS (run in registration order)
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='OAK4 frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='OAK4 tracklets')

        # TILT CORRECTION — the color frame's lens, the camera's own or the recording's, read at the open.
        self._intrinsics: list[list[float]] | None = None
        self.tilt_correction: TiltCorrection = TiltCorrection(reprojection.tilt_correction,
                                                              rotation=int(reprojection.rotation), projection=projection)

        # The delivered frame's transformation, off the first frame of an open, for the depth's alignment.
        self._transformation: dai.ImgTransformation | None = None

    @property
    def connected(self) -> bool:
        return self.device is not None

    @property
    def warps(self) -> bool:
        """The camera straightens and mirrors its models' copy of the color frames: with a pipeline, the sensor's and a
        recording's that are not straight."""
        return self.camera_pipeline is not None and (self.feed is None or self.feed.raw)

    @property
    def straightened(self) -> bool:
        """The frames are straight when delivered: a recording's straightened at their recording."""
        return self.feed is not None and not self.feed.raw

    def start(self) -> None:
        if self.feed is not None:
            self.feed.start()
        super().start()

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self._wake.set()

    def run(self) -> None:
        if self.feed is not None:
            logger.info(f'{self.device_id} waits for the recording to open')
            self._wake.wait(None)                   # the clip info, or a stop
        # The thread opens and starts over when the camera was not there or depthai lost it: one
        # just closed by the last run comes free by itself, a lost one when it is back
        while not self.stop_event.is_set():
            try:
                if self._open():
                    self._wait_open()
            except Exception as e:
                self._warn(f'{self.device_id} camera error: {e}', exc_info=True)
            finally:
                was_open: bool = self.device is not None
                self._close()
                if was_open:
                    logger.info(f'{self.device_id} CLOSED')
            retry: float = time.perf_counter() + RETRY_INTERVAL
            while not self.stop_event.is_set() and self._wake.wait(retry):
                pass                                # a wake other than the stop's waits on to the same moment
        self._frame_callbacks.clear()
        self._tracklet_callbacks.clear()
        self._wake.close()

    def _wait_open(self) -> None:
        """While the device is open: until told to stop, or until depthai reports it lost (a cable, its power, a
        crashed device)."""
        while True:
            self._wake.wait(None)
            if self.stop_event.is_set():
                return
            if self._lost.is_set():
                self._warn(f'{self.device_id} lost, opening the camera again')
                return

    def _device_state(self, device: dai.Device, state: dai.DeviceState) -> None:
        """depthai's report of the device's state, on its monitor thread: any state but RUNNING is a lost device."""
        if state != dai.DeviceState.RUNNING:
            self._lost.set()
            self._wake.set()

    def _warn(self, problem: str, exc_info: bool = False) -> None:
        """A reason there are no frames: logged when it is a new one, not at every retry; with its traceback for an
        exception."""
        if problem != self._problem:
            self._problem = problem
            logger.warning(problem, exc_info=exc_info)

    # ── Open and close ─────────────────────────────────────────────────

    def _open(self) -> bool:
        self._lost.clear()                          # the FAILED of the last close is not this open's
        devices: list[dai.DeviceInfo] = dai.Device.getAllAvailableDevices()    # one scan for the id and its link
        device_list: list[str] = get_device_list(devices=devices)
        if not self.device_id and device_list:
            self.device_id = device_list[0]          # no id in the settings file: the first OAK4 found
            logger.info(f'no device id set: opening the first OAK4 found, {self.device_id} (of {device_list})')
        if not self.device_id:
            self._warn('no OAK4 found (an OAK-D is never opened by this backend)')
            return False
        if self.device_id not in device_list:
            self._warn(f'{self.device_id} NOT AVAILABLE in the OAK4s found: {device_list}')
            return False
        info: dai.DeviceInfo | None = find_device(self.device_id, self.link, devices)
        if info is None:
            self._warn(f'{self.device_id} is gone')
            return False

        self._take_link(info)
        try:
            self._clock_offset = clock_offset()
            self.device = dai.Device(info)
        except Exception as e:
            self._warn(f'{self.device_id} could not open: {e}')
            return False
        # depthai's own reconnect stays on the link it had and holds our queues and controls over it: a lost device
        # is opened again by this open, which reads the link, the lens, the IMU and the clock offset anew
        self.device.setMaxReconnectionAttempts(0)
        self._read_mount_calibration()
        self._update_correction(math.nan, math.nan)
        try:
            self.pipeline = dai.Pipeline(self.device)
            self.pipeline.setDeviceStateCallback(self._device_state)
            control: dai.Node.Input | None = None
            clips: dai.Node.Input | None = None
            warp: ColorWarpNodes | None = (add_color_warp(self.pipeline, self._color_warp(), self.frame_size)
                                           if self.warps else None)
            if self.feed is None:
                frames, control = add_camera(self.pipeline, self.requested_fps, self.resolution)
                if warp is not None:
                    frames.link(warp.frames)
                    self._warp_queue = warp.configs.createInputQueue()
                    self._warped_by = self.tilt_correction.reprojection
            elif warp is not None:
                frames, clips = add_warped_clips(self.pipeline, warp)
            else:
                frames, clips = add_clips(self.pipeline)
            imu: dai.Node.Output | None = add_imu(self.pipeline) if control is not None else None
            system: dai.Node.Output = add_system_logger(self.pipeline)
            if self.depth is not None:
                self.depth.open(self._clock_offset, fed=self.feed is not None)
            if self.camera_pipeline is not None:
                self.camera_pipeline.open(self.pipeline, warp.out if warp is not None else frames, self.requested_fps,
                                          self._clock_offset, self._emit_tracklets, self.depth)
            self._setup_queues(frames, system, control, imu, clips)
            self.pipeline.start()
        except Exception as e:                       # the camera is there and refuses the setup: a retry changes nothing
            logger.error(f'{self.device_id} pipeline failed, not trying again: {e}')
            self._close()
            self.stop_event.set()
            return False

        logger.info(f'{self.device_id} OPEN over {info.protocol}')
        self.device_readout.open(link_name(info.protocol))
        log_platform(self.device, self.device_id)
        log_connected_sensors(self.device, self.device_id)
        self.running = self.settings.running = True
        return True

    def _set_resolution(self, resolution: CameraResolution) -> None:
        self.resolution = resolution
        self.frame_size = direct_size(resolution)
        info: CameraTrackInfo | None = self.feed.info if self.feed is not None else None
        if info is not None and info.size is not None:
            self.frame_size = info.size

    def _take_link(self, info: dai.DeviceInfo) -> None:
        """The frame this link carries. A reopen can land on the other link, so the transformation read off the last
        frames and the depth alignment made from it go too: the next frames bring them back."""
        self._set_resolution(link_resolution(info.protocol, self.sensor.resolution, self.sensor.ethernet_resolution))
        self._transformation = None
        if self.depth is not None:
            self.depth.clear_lens()

    def _update_correction(self, tilt: float, roll: float) -> None:
        """The tilt correction for a reading."""
        self.tilt_correction.update(tilt, roll, self._intrinsics, self.frame_size)
        warp_queue: dai.InputQueue | None = self._warp_queue
        if warp_queue is not None and self.tilt_correction.reprojection is not self._warped_by:
            warp_queue.send(warp_config(self._color_warp(), self.frame_size))
            self._warped_by = self.tilt_correction.reprojection

    def _check_mount(self) -> None:
        """The IMU's mount check against what the straight image is corrected for, the color frame's tilt
        correction."""
        correction: TiltCorrection = self.tilt_correction
        self.imu.check(correction.rotation, correction.tilt, correction.roll)

    def _color_warp(self) -> Warp:
        """How the camera straightens a color frame now."""
        return Warp(self.tilt_correction.reprojection, self.mirror)

    def _close(self) -> None:
        self.running = self.settings.running = False
        if self.feed is not None:
            self.feed.close()
        self._warp_queue = None
        if self.exposure_control is not None:
            self.exposure_control.close()
            self.exposure_control = None
        if self.color_control is not None:
            self.color_control.close()
            self.color_control = None
        if self.ir_lights is not None:
            self.ir_lights.close()
            self.ir_lights = None
        opened: bool = self.pipeline is not None
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
                self.pipeline.wait()
            except Exception as exc:
                logger.debug(f'{self.device_id} pipeline stop: {exc}')
            self.pipeline = None
        if opened and self.camera_pipeline is not None:
            self.camera_pipeline.close()
        if self.depth is not None:
            self.depth.close()
        for queue in self.queues:
            queue.close()
        self.queues.clear()
        if self.device is not None:
            try:
                self.device.close()
            except Exception as exc:
                logger.debug(f'{self.device_id} device close: {exc}')
            self.device = None

        self.video.reset()                                      # they update on a frame, and none come now
        if self.depth is not None:
            self.depth.meter.reset()
        self.device_readout.close()

    def _setup_queues(self, video: dai.Node.Output, system: dai.Node.Output, control: dai.Node.Input | None,
                      imu: dai.Node.Output | None, clips: dai.Node.Input | None) -> None:
        """The host's ends of the camera's own parts: the frames every camera has and the camera's load; the IMU and
        the sensor and IR controls, or with clips the clip input."""
        self.queues.append(output_queue(video, self._video_callback))
        if imu is not None:
            self.queues.append(output_queue(imu, self._imu_callback))
        self.queues.append(output_queue(system, self._system_callback))
        if clips is not None and self.feed is not None:
            self.feed.open(clips.createInputQueue(maxSize=CLIP_QUEUE_SIZE, blocking=False), self.frame_size,
                           self._clock_offset)
        if control is None:
            return
        assert self.device is not None
        queue: dai.InputQueue = control.createInputQueue()
        self.exposure_control = Oak4ExposureControl(self.sensor.exposure, queue)
        self.color_control = ColorControl(self.sensor.color, queue)
        if self.ir_light_settings is not None and has_ir_lights(self.device):     # a camera without them has no IR stage
            self.ir_lights = IrLightControl(self.ir_light_settings, self.device)

    def _read_mount_calibration(self) -> None:
        """At each open, before the pipeline is built: the color frame's lens, this unit's own or the recording's,
        and the unit's IMU's orientation."""
        assert self.device is not None
        self._read_frame_lens()
        self.imu.imu_rotation = imu_rotation_to_camera(self.device, SENSOR_SOCKET, self.device_id)

    def _read_frame_lens(self) -> None:
        """The delivered frames' lens: the color frame's from this unit's calibration, or the recording's."""
        if self.feed is not None:
            self._intrinsics = self.feed.info.intrinsics if self.feed.info is not None else None
        else:
            assert self.device is not None
            self._intrinsics = read_frame_lens(self.device, SENSOR_SOCKET, self.frame_size, self.device_id)
        if self._intrinsics is not None:
            field: float = rectilinear_field(self._intrinsics[0][0], self._intrinsics[0][2], self.frame_size[0])
            logger.info(f'{self.device_id} delivered lens: {self._intrinsics}, field {field:.1f} deg')

    # ── The recording's clips ──────────────────────────────────────────

    def take_clip_info(self, info: CameraTrackInfo) -> None:
        """The recording's camera info, from its feed before its first frame: the first open waits for it."""
        self.mirror = info.mirror                   # the recording's, as its frames were delivered
        self._wake.set()

    def clip_warp(self, imu: ImuReading | None) -> Warp | None:
        """The warp a clip frame goes in with where the camera straightens its models' copy, after its own IMU
        reading: both sides straighten it by its own reading; None where it does not."""
        if not self.warps:
            return None
        self._follow_clip(imu)
        return self._color_warp()

    def emit_clip_depth(self, image: ndarray, timestamp: float, arrival: float, confidence: ndarray | None,
                        alignment: DepthAlignment | None, sent: SentClip) -> None:
        """A recorded depth, with its color frame's stamp and correction, to every callback."""
        if self.depth is not None:
            self.depth.meter.add(arrival, timestamp)
        self._emit_frame(FrameType.DEPTH, image, timestamp, arrival, confidence=confidence, alignment=alignment,
                         sent=sent)

    def _follow_clip(self, imu: ImuReading | None) -> None:
        """A clip frame's own recorded tilt and roll, held as the IMU's and into the correction; the rotation alone
        without them."""
        tilt, roll = (imu.tilt, imu.roll) if imu is not None else (math.nan, math.nan)
        self.imu.hold(tilt, roll)
        if self.feed is not None and self.feed.raw:
            self._update_correction(tilt, roll)

    # ── The queues' callbacks: the hand-over to the contract ───────────

    def _video_callback(self, name: str, msg: dai.ImgFrame) -> None:
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        if self._problem:
            logger.info(f'{self.device_id} delivers frames again')
            self._problem = ''
        feed: ClipFeed | None = self.feed
        sent: SentClip | None = feed.take(msg.getSequenceNum(), arrival) if feed is not None else None
        self.video.add(arrival, timestamp)
        if self.camera_pipeline is not None:
            self.camera_pipeline.video(timestamp)
        if self.exposure_control is not None:
            self.exposure_control.readback(msg)
        if self.color_control is not None:
            self.color_control.readback(msg)
        depth: DepthFrames | None = self.depth
        if self._transformation is None:
            self._transformation = msg.getTransformation()
            if self._intrinsics is not None and depth is not None:
                depth.set_lens(self._transformation, self._intrinsics, self.frame_size)
        imu: ImuReading | None = ImuReading(*self.imu.measured)
        sensor: SensorReading | None = sensor_reading(msg)
        if sent is not None:            # a fed frame carries its recorded readings
            imu, sensor = sent.imu, sent.sensor
            if not self.warps:
                self._follow_clip(imu)
        self._emit_frame(FrameType.VIDEO, packed_nv12(msg), timestamp, arrival, nv12=True, imu=imu, sensor=sensor,
                         sent=sent)
        if depth is None:
            return
        depth.video(timestamp)
        if feed is not None and sent is not None:
            feed.take_depth(msg.getSequenceNum(), timestamp, sent, arrival)

    def _emit_depth(self, image: ndarray, timestamp: float, arrival: float, alignment: DepthAlignment,
                    confidence: ndarray) -> None:
        """The depth frames (`DepthFrames`), to every callback."""
        self._emit_frame(FrameType.DEPTH, image, timestamp, arrival, alignment=alignment, confidence=confidence)

    def _system_callback(self, name: str, msg: dai.SystemInformationRVC4) -> None:
        self.device_readout.system(msg)

    def _imu_callback(self, name: str, msg: dai.IMUData) -> None:
        imu: ImuSettings = self.imu_settings
        if self.imu.update(accelerometer_samples(msg), (imu.zero_tilt, imu.zero_roll)):
            self._update_correction(*self.imu.measured)

    def _emit_frame(self, kind: FrameType, image: ndarray, timestamp: float, arrival: float, nv12: bool = False,
                    imu: ImuReading | None = None, sensor: SensorReading | None = None, alignment: DepthAlignment | None = None,
                    confidence: ndarray | None = None, sent: SentClip | None = None) -> None:
        """The hand-over: the frame, with its capture time (`capture_time`) and its arrival, goes to every callback;
        none after `stop()`."""
        if not self.running:
            return
        # the correction follows the sender where the camera warps, so a clip frame has its own by now
        reprojection: Reprojection | None = (sent.reprojection if sent is not None and self.warps
                                             else self.tilt_correction.reprojection)
        self._frame_callbacks(CameraFrame(cam_id=self.cam_id, kind=kind, image=image, timestamp=timestamp,
                                         nv12=nv12, mirror=self.mirror,
                                         reprojection=None if self.straightened else reprojection,
                                         imu=imu, sensor=sensor,
                                         intrinsics=self._intrinsics, alignment=alignment, arrival=arrival,
                                         confidence=confidence, source_frame=sent.source_frame if sent is not None else None,
                                         straightened=self.straightened and kind != FrameType.DEPTH))

    def _emit_tracklets(self, tracklets: list[CameraTracklet], timestamp: float, arrival: float,
                        players: TrackletDict[None] | None) -> None:
        """A frame's tracklets from the pipeline to every callback, with the players its pose stages hold; in the
        straight image, which the models always see."""
        if not self.running:
            return
        self._tracklet_callbacks(CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets,
                                                arrival=arrival, straightened=True, players=players))

    # ── CameraSource ───────────────────────────────────────────────────

    def update(self, now: float) -> None:
        """The parts' readings and verdicts at `now` (perf_counter), and the camera's from them, on the app's tick: the
        video and the depth against `requested_fps`, the IMU against the correction, the device's link against the
        user's."""
        self.video.update(now, self.requested_fps)
        if self.depth is not None:
            self.depth.meter.update(now, self.requested_fps)
        self._check_mount()
        self.device_readout.update()
        self.parts.update(self.running)

    def status(self) -> CameraStatus:
        return self.parts.status

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)
