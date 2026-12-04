"""One OAK4 camera on depthai 3 (https://docs.luxonis.com/software-v3/depthai), as a `CameraSource`: its frames,
its depth, the tracklets, poses and player masks of its model chain, and its parts' readings and verdicts (OAK4.md); on its sensor, or fed a
recording's clips through its own pipeline."""

import logging
import math
import time
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock, Thread

import depthai as dai
from numpy import ndarray

from .. import CameraPlayers, TrackletDict, CameraParts, CameraStatus, ImuReadout, ImuSettings, StreamMeter, CameraResolution, CameraFrame, DepthAlignment, FrameReadings, CameraCrop, CameraMasks, CameraPose, CameraPoses, CameraTracklet, CameraTracklets, FrameType, CameraFrameCallback, CameraMasksCallback, CameraPosesCallback, \
    CameraTrackletCallback, TiltCorrection, Reprojection, ReprojectionPlacement, ClipFrame, ClipInfo, ClipSource
from ..geometry import MountConfig, mode_size, rectilinear_field, frame_summary, require_resolution, missing_lens_report
from ..oak_device import clock_offset, capture_time, read_lens_calibration, lens_report, \
    imu_rotation_to_camera, log_connected_sensors, IrLightControl, IrLightSettings, has_ir_lights, accelerometer_samples, camera_tracklet, \
    system_readings, device_warp_orientation, calibrate, CameraPersonDetectorSettings, SequenceGaps, WarpSettings
from modules.utils import Broadcast, DropWarning, Waker

from .calibration import read_frame_lens
from .clip_input import ClipDepth, ClipInput, SentClip
from .color_warp import ColorWarpNodes, Warp, add_color_warp, warp_config
from .control import DepthControl, DetectorControl, Oak4SensorControl, PoseCropControl
from .device import get_device_list, find_device, link_name, link_resolution, log_platform, CameraLink
from .imu import IMU_BOARD_ROLL
from .messages import packed_nv12
from .models import ModelChain
from .player_masks import unpack_masks
from .sensor import SENSOR_SOCKET, DepthModel
from .pipeline import add_camera, add_clips, add_warped_clips, build_pipeline, check_placement, delivered_size, ModelChainOutputs, PipelineOutputs
from .pose_crop import CameraPoseCropSettings, unpack_crops
from .pose_gather import unpack_poses
from .slot_join import SlotJoin
from .lost_poses import LostPoses
from .depth_frames import DepthFrames
from .settings import DepthSettings, Oak4CameraSettings

logger = logging.getLogger(__name__)

QUEUE_SIZE: int = 1         # the newest frame only: a frame the host did not take in time is dropped, not queued
CLIP_QUEUE_SIZE: int = 1    # the host's clip queue; a send that finds it full drops the oldest
RETRY_INTERVAL: float = 1.0     # s between two tries to find and open the camera
FRAME_TIMEOUT: float = 5.0      # s without a frame while open: the camera is opened again
FIRST_FRAME_GRACE: float = 10.0 # s on top of the timeout for the first frame, while the models load
FRAME_CHECK: float = 0.5        # s between two looks at the time of the last frame


class Camera(Thread):
    """A `CameraSource` on an OAK4: its frames, its depth, the tracklets of its model chain, and its parts' readings and
    verdicts (its video, its depth, its IMU); with
    `clips`, the recording's frames go through the device in place of the sensor's, without its Neural Depth, its IMU and
    its sensor and IR controls, and the recording's depth goes out beside them."""

    def __init__(self, settings: Oak4CameraSettings, cam_id: int = 0, depth_model: DepthModel = DepthModel.OFF,
                 depth: DepthSettings | None = None, ir_lights: IrLightSettings | None = None,
                 warp: WarpSettings | None = None, clips: ClipSource | None = None,
                 model_chain: ModelChain = ModelChain.OFF, detector: CameraPersonDetectorSettings | None = None,
                 crop: CameraPoseCropSettings | None = None, max_players: int = 1,
                 reprojection_placement: ReprojectionPlacement = ReprojectionPlacement.PC) -> None:
        """`depth_model`: the camera delivers depth, its own Neural Depth or with `clips` the recording's, by the live
        filters of `depth`; OFF, no depth. `ir_lights`: the device's IR lights, which light the mono cameras for
        depth; None, the camera leaves them as they are. `warp`: the app's
        device warp calibration and Straighten, for a grey camera; None, the warp at 0 and 0 with no Straighten.
        `model_chain`: the models that run on the camera, its detector with the thresholds of `detector`, a mask chain
        with each frame's player masks (`add_masks_callback`); a pose chain picks the up to `max_players` players it
        poses by the gates of `crop`, and cuts their crops by its padding. `reprojection_placement`: where
        the grey frame, or the color frame's models' copy, is straightened."""
        if depth_model != DepthModel.OFF and depth is None:
            raise ValueError(f'the OAK4: depth_model {depth_model.name} takes the filters of a depth group, which this '
                             f'app has not')
        if model_chain != ModelChain.OFF and detector is None:
            raise ValueError(f'the OAK4: model_chain {model_chain.name} takes the thresholds of a detector, which this '
                             f'app has not')
        if model_chain.poses and crop is None:
            raise ValueError(f'the OAK4: model_chain {model_chain.name} picks and cuts its players by the settings '
                             f'of a pose crop, which this app has not')
        self.detector: CameraPersonDetectorSettings | None = detector
        self.crop: CameraPoseCropSettings | None = crop
        self.max_players: int = max_players
        self.warp: WarpSettings | None = warp
        super().__init__()
        self.stop_event = Event()
        self.clips: ClipSource | None = clips
        self.clip_info: ClipInfo | None = None      # with clips, the recording's, before the first open
        self._wake: Waker = Waker()                 # the first open's wait for the clip info: set by it and by `stop()`
        self.running: bool = False
        self._problem: str = ''             # why there are no frames, as logged; '' while they come
        self._clock_offset: float = clock_offset()  # perf_counter less depthai's clock, read anew at each open
        self._last_frame: float = 0.0

        self.cam_id: int = cam_id

        # SETTINGS (reactive)
        self.settings: Oak4CameraSettings = settings

        # FIXED SETTINGS (read from INIT fields once)
        self.device_id: str =           settings.device_id
        self.link: CameraLink =         settings.link
        self.model_path: str =          settings.model_path
        self.fps: float =               settings.requested_fps
        self.color: bool =              settings.color
        self.depth_settings: DepthSettings | None = depth
        self.ir_light_settings: IrLightSettings | None = ir_lights
        self.delivers_depth: bool =     depth_model != DepthModel.OFF
        self.depth_model: DepthModel =  depth_model if clips is None else DepthModel.OFF     # on the device: a recording's depth is its own
        check_placement(self.color, reprojection_placement, settings.projection)
        if model_chain.poses and reprojection_placement != ReprojectionPlacement.CAMERA:
            raise ValueError(f'the OAK4: model_chain {model_chain.name} with reprojection_placement PC is not built; its '
                             f'poses are in the straight image')
        self.on_device: bool =          reprojection_placement == ReprojectionPlacement.CAMERA
        for resolution in (settings.resolution, settings.ethernet_resolution):
            require_resolution(self.color, resolution, f'OAK4 {self.device_id}')

        self.mount_config: MountConfig = MountConfig(
            rotation=int(settings.rotation),
            mirror=settings.mirror,
            fov=settings.fov,
            projection=settings.projection,
            view_tilt=settings.view_tilt,
            tilt=settings.view_tilt,
        )
        self._corrected: bool = False       # the grey frame's device warp corrects for `mount_config`'s tilt and roll
        self.resolution: CameraResolution = settings.resolution     # until `_take_link` knows the link
        self.frame_height: int = 0
        self.frame_size: tuple[int, int] = (0, 0)
        self._set_resolution(settings.resolution)
        self.model_chain: ModelChain = model_chain
        # DROPS — the camera's own, each what of it
        stage: str = f'Camera {cam_id}'
        self.tracklet_drops: DropWarning = DropWarning(stage, 'tracklets')
        self.crop_drops: DropWarning = DropWarning(stage, 'crops')
        self.pose_drops: DropWarning = DropWarning(stage, 'poses')
        self.mask_drops: DropWarning = DropWarning(stage, 'masks')
        self.clip_drops: DropWarning = DropWarning(stage, 'clips')
        self.depth_drops: DropWarning = DropWarning(stage, 'depth')

        self.slot_join: SlotJoin | None = SlotJoin(on_dropped=self.tracklet_drops.add) if model_chain.poses else None
        self.players: CameraPlayers | None = CameraPlayers() if model_chain.poses else None
        self._join_lock: Lock = Lock()          # the join's two threads hand its frames on one at a time, in order

        self.lost_poses: LostPoses | None = LostPoses() if model_chain.poses else None

        # DEVICE — its pipeline and queues are made in `_open` and closed with it.
        self.device: dai.Device | None = None
        self.pipeline: dai.Pipeline | None = None
        self.queues: list[dai.MessageQueue] = []
        self.control: Oak4SensorControl | None = None
        self.ir_lights: IrLightControl | None = None
        self.depth_control: DepthControl | None = None
        self.crop_control: PoseCropControl | None = None
        self.detector_control: DetectorControl | None = None
        self.clip_input: ClipInput | None = None    # the open device's clip queue, with clips
        # PARTS — each its own readings' writer
        self.video: StreamMeter = StreamMeter(settings.sensor, 'video')
        self.depth_meter: StreamMeter | None = StreamMeter(depth, 'depth') if depth is not None and self.delivers_depth else None
        self.imu: ImuReadout = ImuReadout(settings.imu, IMU_BOARD_ROLL)
        self.parts: CameraParts = CameraParts(settings, self.video, self.depth_meter, self.imu)
        self._link_used: str = ''           # the link the open device is on; '' while closed
        self.depth: DepthFrames = DepthFrames(self.depth_meter, self.depth_drops, self.device_id, self._emit_depth)
        self._warp_queue: dai.InputQueue | None = None          # the open device's color warp, live
        self._warped_by: Reprojection | None = None             # the reprojection it was last sent
        # The mirror of the color frames, or the recording's: left to the frame's flag, and the color warp's in the models'
        # copy (`warps`); the grey frame's warp mirrors on the device
        self.mirror: bool = self.color and settings.mirror

        # CALLBACKS (run in registration order)
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='OAK4 frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='OAK4 tracklets')
        self._poses_callbacks: Broadcast[[CameraPoses]] = Broadcast(name='OAK4 poses')
        self._masks_callbacks: Broadcast[[CameraMasks]] = Broadcast(name='OAK4 masks')
        self._crop_gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} crops')   # the open device's
        self._pose_gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} poses')
        self._mask_gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} masks')
        self._tracklet_gaps: SequenceGaps = SequenceGaps(f'cam {cam_id} tracklets')

        self._straighten: Event = Event()           # Straighten pressed, for the camera's thread

        # TILT CORRECTION — the color frame's lens, the camera's own or the recording's, read at the open.
        self._intrinsics: list[list[float]] | None = None
        # the grey frame comes turned by the device's warp
        self.tilt_correction: TiltCorrection = TiltCorrection(settings.tilt_correction, settings.view_tilt,
                                                              int(settings.rotation) if self.color else 0, settings.projection)

        # The delivered frame's transformation, off the first frame of an open, for the depth's alignment.
        self._transformation: dai.ImgTransformation | None = None

    @property
    def connected(self) -> bool:
        return self.device is not None

    @property
    def raw_clips(self) -> bool:
        """The recording's frames are not straight (`ClipInfo.straightened` False)."""
        return self.clip_info is not None and self.clip_info.straightened is False

    @property
    def warps(self) -> bool:
        """The camera straightens and mirrors its models' copy of the color frames: at CAMERA, the sensor's and a
        recording's that are not straight."""
        return self.color and self.on_device and (self.clips is None or self.raw_clips)

    @property
    def straightened(self) -> bool:
        """The frames are straight when delivered: by the grey frame's warp, or at their recording."""
        return not self.color if self.clips is None else not self.raw_clips

    @property
    def models_straight(self) -> bool:
        """What the models find is in the straight image: in their straightened copy, or as the frames are."""
        return self.warps or self.straightened

    def start(self) -> None:
        if self.clips is not None:
            self.clips.add_frame_callback(self._clip_callback)      # once: the player has no way to take it back
            self.clips.add_info_callback(self._info_callback)
        if self.warp is not None:
            self.warp.bind(WarpSettings.straighten, self._on_straighten)
        super().start()

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self._wake.set()

    def run(self) -> None:
        if self.clips is not None:
            logger.info(f'{self.device_id} waits for the recording to open')
            self._wake.wait(None)                   # the clip info, or a stop
        # The thread opens and starts over when the camera was not there or its frames stopped: one
        # just closed by the last run comes free by itself, a lost one when it is back
        while not self.stop_event.is_set():
            try:
                if self._open():
                    self._watch_frames()
            except Exception as e:
                self._warn(f'{self.device_id} camera error: {e}', exc_info=True)
            finally:
                was_open: bool = self.device is not None
                self._close()
                if was_open:
                    logger.info(f'{self.device_id} CLOSED')
            self.stop_event.wait(RETRY_INTERVAL)
        if self.warp is not None:
            self.warp.unbind(WarpSettings.straighten, self._on_straighten)
        self._frame_callbacks.clear()
        self._tracklet_callbacks.clear()
        self._poses_callbacks.clear()
        self._masks_callbacks.clear()
        self._wake.close()

    def _last_sign(self) -> float:
        """The moment the wait for a frame counts from: the last frame's, and with clips no earlier than the send of
        the oldest frame not back yet; now while none is out, as a stopped or paused player sends nothing."""
        if self.clips is None:
            return self._last_frame
        sent: float | None = self.clip_input.oldest_out() if self.clip_input is not None else None
        return max(self._last_frame, sent) if sent is not None else time.perf_counter()

    def _watch_frames(self) -> None:
        """Until told to stop, until the frames have stopped (a cable, its power, a crashed device), or until a
        Straighten calibrates the warp anew."""
        while not self.stop_event.wait(FRAME_CHECK):
            if time.perf_counter() - self._last_sign() > FRAME_TIMEOUT:
                self._warn(f'no frame for {FRAME_TIMEOUT:.0f} s, opening the camera again')
                return
            if self._straighten.is_set():
                self._straighten.clear()
                if self._calibrate():
                    return

    def _warn(self, problem: str, exc_info: bool = False) -> None:
        """A reason there are no frames: logged when it is a new one, not at every retry; with its traceback for an
        exception."""
        if problem != self._problem:
            self._problem = problem
            logger.warning(problem, exc_info=exc_info)

    # ── Open and close ─────────────────────────────────────────────────

    def _open(self) -> bool:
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
        self._read_mount_calibration()
        self._update_correction(math.nan, math.nan)
        if not self.color:
            self._set_orientation()
            self._log_frame_geometry()
        try:
            self.pipeline = dai.Pipeline(self.device)
            control: dai.Node.Input | None = None
            clips: dai.Node.Input | None = None
            warp: ColorWarpNodes | None = (add_color_warp(self.pipeline, self._color_warp(), self.frame_size)
                                           if self.warps else None)
            if self.clips is None:
                frames, control = add_camera(self.pipeline, self.fps, self.color, self.resolution, self.mount_config,
                                             frame_height=self.frame_height)
                if warp is not None:
                    frames.link(warp.frames)
                    self._warp_queue = warp.configs.createInputQueue()
                    self._warped_by = self.tilt_correction.reprojection
            elif warp is not None:
                frames, clips = add_warped_clips(self.pipeline, warp)
            else:
                frames, clips = add_clips(self.pipeline)
            outputs: PipelineOutputs = build_pipeline(self.pipeline, frames, warp.out if warp is not None else frames, control,
                                                      self.fps, self.model_chain, Path(self.model_path),
                                                      depth_model=self.depth_model, cam_id=self.cam_id,
                                                      max_players=self.max_players, detector=self.detector)
            if self.slot_join is not None:
                self.slot_join.clear()        # the new pipeline numbers its frames anew
            if self.players is not None:
                with self._join_lock:
                    self.players.clear()
            if self.lost_poses is not None:
                self.lost_poses.clear()
            self._setup_queues(outputs, clips)
            self.pipeline.start()
        except Exception as e:                       # the camera is there and refuses the setup: a retry changes nothing
            logger.error(f'{self.device_id} pipeline failed, not trying again: {e}')
            self._close()
            self.stop_event.set()
            return False

        logger.info(f'{self.device_id} OPEN over {info.protocol}')
        self._link_used = self.settings.link_used = link_name(info.protocol)
        log_platform(self.device, self.device_id)
        log_connected_sensors(self.device, self.device_id)
        self._last_frame = time.perf_counter() + FIRST_FRAME_GRACE
        self.running = self.settings.running = True
        return True

    def _set_resolution(self, resolution: CameraResolution) -> None:
        self.resolution = resolution
        self.frame_height = self.settings.frame_height
        self.frame_size = delivered_size(self.color, resolution, self.frame_height)
        if self.clip_info is not None and self.clip_info.size is not None:
            self.frame_size = self.clip_info.size

    def _take_link(self, info: dai.DeviceInfo) -> None:
        """The frame this link carries. A reopen can land on the other link, so the transformation read off the last
        frames and the depth alignment made from it go too: the next frames bring them back."""
        self._set_resolution(link_resolution(info.protocol, self.settings.resolution, self.settings.ethernet_resolution))
        self._transformation = None
        self.depth.clear_lens()

    def _set_orientation(self) -> None:
        """The tilt and roll the grey frame's device warp undoes, for this open (`device_warp_orientation`)."""
        self.mount_config = device_warp_orientation(self.settings, self.warp, self.settings.imu, self.mount_config, self.device_id)
        self._corrected = self.settings.tilt_correction

    def _on_straighten(self, value=None) -> None:
        """Straighten pressed, on the panel's thread: the camera's thread calibrates (`_calibrate`)."""
        self._straighten.set()

    def _calibrate(self) -> bool:
        """Straighten, on the camera's thread: the IMU's raw reading into the calibration, for the reopen that
        follows; False, logged, with tilt_correction off."""
        if not self.settings.tilt_correction:
            logger.info(f'{self.device_id} Straighten does nothing with tilt_correction off')
            return False
        assert self.warp is not None                # Straighten is bound only with the warp's group
        return calibrate(self.warp, self.imu, self.device_id)

    def _update_correction(self, tilt: float, roll: float) -> None:
        """The tilt correction for a reading."""
        self.tilt_correction.update(tilt, roll, self._intrinsics, self.frame_size)
        warp_queue: dai.InputQueue | None = self._warp_queue
        if warp_queue is not None and self.tilt_correction.reprojection is not self._warped_by:
            warp_queue.send(warp_config(self._color_warp(), self.frame_size))
            self._warped_by = self.tilt_correction.reprojection

    def _check_mount(self) -> None:
        """The IMU's mount check against what the straight image is corrected for: the color frame's tilt correction,
        the grey frame's device warp (`mount_config`)."""
        if self.color:
            correction: TiltCorrection = self.tilt_correction
            self.imu.check(correction.rotation, correction.tilt, correction.roll)
        elif self._corrected:
            mount: MountConfig = self.mount_config
            self.imu.check(mount.rotation, mount.tilt, mount.roll)
        else:
            self.imu.uncorrected()

    def _color_warp(self) -> Warp:
        """How the camera straightens a color frame now."""
        return Warp(self.tilt_correction.reprojection, self.mirror)

    def _close(self) -> None:
        self.running = self.settings.running = False
        self.clip_input = None
        self._warp_queue = None
        if self.control is not None:
            self.control.close()
            self.control = None
        if self.ir_lights is not None:
            self.ir_lights.close()
            self.ir_lights = None
        if self.depth_control is not None:
            self.depth_control.close()
            self.depth_control = None
        if self.crop_control is not None:
            self.crop_control.close()
            self.crop_control = None
        if self.detector_control is not None:
            self.detector_control.close()
            self.detector_control = None
        self.depth.close()
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
                self.pipeline.wait()
            except Exception as exc:
                logger.debug(f'{self.device_id} pipeline stop: {exc}')
            self.pipeline = None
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
        if self.depth_meter is not None:
            self.depth_meter.reset()
        settings: Oak4CameraSettings = self.settings
        settings.cpu = settings.memory = settings.temperature = 0.0
        self._link_used = settings.link_used = ''

    def _setup_queues(self, outputs: PipelineOutputs, clips: dai.Node.Input | None = None) -> None:
        """The host's ends of the pipeline: the frames every camera has, the tracklets with a model, the depth with a
        depth model, the camera's load; the IMU and the sensor and IR controls, or with clips the clip input."""
        video: dai.MessageQueue = outputs.video.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        video.addCallback(self._video_callback)
        self.queues.append(video)
        if outputs.chain is not None:
            self._setup_chain(outputs.chain)
        if outputs.depth is not None:
            depth: dai.MessageQueue = outputs.depth.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            depth.addCallback(self.depth.depth)
            self.queues.append(depth)
            self.depth.open(self._clock_offset)
        if outputs.imu is not None:
            imu: dai.MessageQueue = outputs.imu.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            imu.addCallback(self._imu_callback)
            self.queues.append(imu)
        system: dai.MessageQueue = outputs.system.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        system.addCallback(self._system_callback)
        self.queues.append(system)
        if clips is not None:
            info: ClipInfo | None = self.clip_info
            self.clip_input = ClipInput(clips.createInputQueue(maxSize=CLIP_QUEUE_SIZE, blocking=False),
                                        self.frame_size, info.intrinsics if info is not None else None, self.cam_id, self._clock_offset)
        if outputs.control is None:
            return
        control: dai.InputQueue = outputs.control.createInputQueue()
        assert self.device is not None
        self.control = Oak4SensorControl(self.settings.sensor, self.settings.color_sensor, control)
        if self.ir_light_settings is not None and has_ir_lights(self.device):     # a camera without them has no IR stage
            self.ir_lights = IrLightControl(self.ir_light_settings, self.device)
        if outputs.depth_config is not None and self.depth_settings is not None:
            self.depth_control = DepthControl(self.depth_settings, outputs.depth_config.createInputQueue())

    def _setup_chain(self, chain: ModelChainOutputs) -> None:
        """The host's ends of the model chain: its tracklets, its crop lists, its poses and its masks, and the settings it
        runs by."""
        assert self.detector is not None            # a chain's, refused without
        self._tracklet_gaps = SequenceGaps(f'cam {self.cam_id} tracklets')
        tracklets: dai.MessageQueue = chain.tracklets.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        tracklets.addCallback(self._tracker_callback)
        self.queues.append(tracklets)
        self.detector_control = DetectorControl(self.detector, chain.detector_config.createInputQueue(),
                                                chain.nms_settings.createInputQueue())
        if chain.crops is not None:
            self._crop_gaps = SequenceGaps(f'cam {self.cam_id} crops')
            crops: dai.MessageQueue = chain.crops.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            crops.addCallback(self._crops_callback)
            self.queues.append(crops)
        if chain.poses is not None:
            self._pose_gaps = SequenceGaps(f'cam {self.cam_id} poses')
            poses: dai.MessageQueue = chain.poses.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            poses.addCallback(self._poses_callback)
            self.queues.append(poses)
        if chain.masks is not None:
            self._mask_gaps = SequenceGaps(f'cam {self.cam_id} masks')
            masks: dai.MessageQueue = chain.masks.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            masks.addCallback(self._masks_callback)
            self.queues.append(masks)
        if chain.crop_settings is not None:
            assert self.crop is not None
            self.crop_control = PoseCropControl(self.crop, chain.crop_settings.createInputQueue())

    def _log_frame_geometry(self) -> None:
        """The window the grey frame's warp delivers and where the sensor covers it, pure geometry
        from the settings file, logged so a rig check reads the horizon row off the log."""
        src: tuple[int, int] = mode_size(self.resolution)
        logger.info(f'{self.device_id} {frame_summary(src, self.frame_size, self.mount_config)}')

    def _read_mount_calibration(self) -> None:
        """At each open, before the pipeline is built: the lens, the color frame's or the one the grey frame's warp is
        built from, this unit's own or the recording's, and the unit's IMU's orientation."""
        assert self.device is not None
        self._read_frame_lens()
        src: tuple[int, int] = mode_size(self.resolution)
        lens = None if self.color else read_lens_calibration(self.device, SENSOR_SOCKET, src, self.device_id)
        if lens is not None:
            logger.info(f'{self.device_id} {lens_report(lens, src)}')
        self.mount_config = replace(self.mount_config, lens=lens)
        missing: str | None = None if self.color else missing_lens_report(self.mount_config)
        if missing is not None:
            logger.error(f'{self.device_id} {missing}')
        self.imu.imu_rotation = imu_rotation_to_camera(self.device, SENSOR_SOCKET, self.device_id)

    def _read_frame_lens(self) -> None:
        """The delivered frames' lens: the color frame's from this unit's calibration, or the recording's."""
        if self.clips is not None:
            self._intrinsics = self.clip_info.intrinsics if self.clip_info is not None else None
        elif self.color:
            assert self.device is not None
            self._intrinsics = read_frame_lens(self.device, SENSOR_SOCKET, self.frame_size, self.device_id)
        if self._intrinsics is not None:
            field: float = rectilinear_field(self._intrinsics[0][0], self._intrinsics[0][2], self.frame_size[0])
            logger.info(f'{self.device_id} delivered lens: {self._intrinsics}, field {field:.1f} deg')

    # ── The recording's clips ──────────────────────────────────────────

    def _clip_callback(self, clip: ClipFrame) -> None:
        """The player's clip frame of this camera, to the open device's clip input; nothing while it is closed. A depth,
        with a depth group, waits there for its color frame to come back."""
        clip_input: ClipInput | None = self.clip_input
        if not self.running or clip_input is None or clip.cam_id != self.cam_id:
            return
        if clip.kind == FrameType.DEPTH:
            if self.delivers_depth:
                self._emit_clip_depth(clip_input.put_depth(clip))
        elif self.warps:
            self._follow_clip(clip.readings)        # before the frame goes: both sides straighten it by its own reading
            clip_input.send(clip, self._color_warp())
        else:
            clip_input.send(clip)

    def _emit_clip_depth(self, depth: ClipDepth | None) -> None:
        """A recorded depth, at its color frame's return or at once after it, with that frame's stamp and correction."""
        if depth is None:
            return
        arrival: float = time.perf_counter()
        if self.depth_meter is not None:
            self.depth_meter.add(arrival, depth.timestamp)
        self._emit_frame(FrameType.DEPTH, depth.depth.image, depth.timestamp, arrival, confidence=depth.depth.confidence,
                         alignment=self.clip_info.depth_alignment if self.clip_info is not None else None, sent=depth.color)

    def _info_callback(self, info: ClipInfo) -> None:
        """The recording's clip info, on the player's thread, before its first frame: the first open waits for it."""
        if info.cam_id != self.cam_id:
            return
        self.clip_info = info
        self.mirror = info.mirror                   # the recording's, as its frames were delivered
        self._wake.set()

    def _follow_clip(self, readings: FrameReadings | None) -> None:
        """A clip frame's own recorded tilt and roll, held as the IMU's and into the correction; the rotation alone
        without them."""
        tilt, roll = (readings.tilt, readings.roll) if readings is not None else (math.nan, math.nan)
        self.imu.hold(tilt, roll)
        if self.raw_clips:
            self._update_correction(tilt, roll)

    # ── The queues' callbacks: the hand-over to the contract ───────────

    def _video_callback(self, name: str, msg: dai.ImgFrame) -> None:
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        self._last_frame = arrival
        if self._problem:
            logger.info(f'{self.device_id} delivers frames again')
            self._problem = ''
        clip_input: ClipInput | None = self.clip_input
        sent: SentClip | None = None
        if clip_input is not None:
            self.clip_drops.add(clip_input.returned.count(msg.getSequenceNum()))
            self.clip_drops.warn(arrival)
            sent = clip_input.take(msg.getSequenceNum())
        self.video.add(arrival, timestamp)
        if self.lost_poses is not None:
            self.lost_poses.note(timestamp)
        if self.control is not None:
            self.control.readback(msg)
        if self._transformation is None:
            self._transformation = msg.getTransformation()
            if self.color and self._intrinsics is not None:
                self.depth.set_lens(self._transformation, self._intrinsics, self.frame_size)
        if msg.getType() == dai.ImgFrame.Type.NV12:
            frame_readings: FrameReadings | None = self._frame_readings(msg)
            if sent is not None:
                frame_readings = sent.readings
                if not self.warps:
                    self._follow_clip(frame_readings)
            self._emit_frame(FrameType.VIDEO, packed_nv12(msg), timestamp, arrival, nv12=True, readings=frame_readings,
                             sent=sent)
        else:
            self._emit_frame(FrameType.VIDEO, msg.getCvFrame(), timestamp, arrival, readings=self._frame_readings(msg))
        self.depth.video(timestamp)
        if clip_input is not None and sent is not None and self.delivers_depth:
            depth, missed = clip_input.take_depth(msg.getSequenceNum(), timestamp, sent)
            self._emit_clip_depth(depth)
            if missed and self.clip_info is not None and self.clip_info.depth:
                self.depth_drops.add()
                self.depth_drops.warn(arrival)

    def _frame_readings(self, msg: dai.ImgFrame) -> FrameReadings:
        """The IMU's latest tilt and roll, and the exposure (µs) and ISO this frame was taken with."""
        tilt, roll = self.imu.measured
        return FrameReadings(tilt, roll, int(msg.getExposureTime().total_seconds() * 1000000), msg.getSensitivity())

    def _emit_depth(self, image: ndarray, timestamp: float, arrival: float, alignment: DepthAlignment,
                    confidence: ndarray) -> None:
        """The depth frames (`DepthFrames`), to every callback."""
        self._emit_frame(FrameType.DEPTH, image, timestamp, arrival, alignment=alignment, confidence=confidence)

    def _tracker_callback(self, name: str, msg: dai.Tracklets) -> None:
        """The hand-over of the device's tracklets: the contract's, with the capture time of the frame they were found
        in, numbered as it, so without a join a number skipped is a frame without tracklets. In the two-model chain the
        slots come with the crop list (`_crops_callback`), and the tracklets wait in the join for them."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        tracklets: list[CameraTracklet] = [camera_tracklet(t, self.cam_id, timestamp) for t in msg.tracklets]
        if self.slot_join is None:
            self.tracklet_drops.add(self._tracklet_gaps.count(msg.getSequenceNum()))
            self.tracklet_drops.warn(arrival)
            self._emit_tracklets(tracklets, timestamp, arrival)
            return
        with self._join_lock:
            for frame_time, joined, crops in self.slot_join.put_tracklets(msg.getSequenceNum(), timestamp, tracklets):
                self._emit_tracklets(joined, frame_time, arrival, crops)
        self.tracklet_drops.warn(arrival)

    def _crops_callback(self, name: str, msg: dai.Buffer) -> None:
        """One frame's crop list, ahead of its poses: its players' slots to the join. It is numbered as its frame, so a
        number skipped is a frame whose list was dropped."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg, self._clock_offset)
        self.crop_drops.add(self._crop_gaps.count(msg.getSequenceNum()))
        self.crop_drops.warn(arrival)
        crops: list[CameraCrop] = unpack_crops(bytes(msg.getData()))
        if self.slot_join is not None:
            with self._join_lock:
                for frame_time, joined, held in self.slot_join.put_crops(msg.getSequenceNum(), timestamp, crops):
                    self._emit_tracklets(joined, frame_time, arrival, held)
            self.tracklet_drops.warn(arrival)

    def _poses_callback(self, name: str, msg: dai.Buffer) -> None:
        """The hand-over of one frame's poses (`add_pose_gather`): its players' points and crops in the models' frame. They
        are numbered as their frame, so a number skipped is a frame without poses; a frame before it whose poses never
        came goes out first, with the last players missing."""
        arrival: float = time.perf_counter()
        self.pose_drops.add(self._pose_gaps.count(msg.getSequenceNum()))
        self.pose_drops.warn(arrival)
        timestamp: float = capture_time(msg, self._clock_offset)
        poses: list[CameraPose] = unpack_poses(bytes(msg.getData()))
        lost: list[tuple[float, list[CameraPose]]] = self.lost_poses.before(timestamp, poses) if self.lost_poses is not None else []
        for lost_time, missing in lost:
            self._emit_poses(missing, lost_time)
        self._emit_poses(poses, timestamp)

    def _masks_callback(self, name: str, msg: dai.ImgDetections) -> None:
        """The hand-over of one frame's player masks (`add_player_masks`). They are numbered as their frame, one for each
        frame the detector ran on, so a number skipped is a frame the detector skipped or a mask dropped."""
        self.mask_drops.add(self._mask_gaps.count(msg.getSequenceNum()))
        self.mask_drops.warn(time.perf_counter())
        image, slots = unpack_masks(msg)
        if self.running:
            self._masks_callbacks(CameraMasks(self.cam_id, capture_time(msg, self._clock_offset), image, slots,
                                              straightened=self.models_straight))

    def _system_callback(self, name: str, msg: dai.SystemInformationRVC4) -> None:
        self.settings.cpu = msg.cpuAvgUsage.average * 100.0
        system_readings(self.settings, msg)

    def _imu_callback(self, name: str, msg: dai.IMUData) -> None:
        imu: ImuSettings = self.settings.imu
        if self.imu.update(accelerometer_samples(msg), (imu.zero_tilt, imu.zero_roll)) and self.color:      # the grey frame's warp follows Straighten
            self._update_correction(*self.imu.measured)

    def _emit_frame(self, kind: FrameType, image: ndarray, timestamp: float, arrival: float, nv12: bool = False,
                    readings: FrameReadings | None = None, alignment: DepthAlignment | None = None,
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
                                         readings=readings,
                                         intrinsics=self._intrinsics, alignment=alignment, arrival=arrival,
                                         confidence=confidence, source_frame=sent.source_frame if sent is not None else None,
                                         straightened=self.straightened and kind != FrameType.DEPTH))

    def _emit_tracklets(self, tracklets: list[CameraTracklet], timestamp: float, arrival: float,
                        crops: list[CameraCrop] | None = None) -> None:
        """A frame's tracklets to every callback; of a pose chain with the players it holds, made with its crop list."""
        if not self.running:
            return
        players: TrackletDict[None] | None = self.players.update(tracklets, crops) if self.players is not None else None
        self._tracklet_callbacks(CameraTracklets(cam_id=self.cam_id, timestamp=timestamp, tracklets=tracklets,
                                                arrival=arrival, straightened=self.models_straight, players=players))

    def _emit_poses(self, poses: list[CameraPose], timestamp: float) -> None:
        if not self.running:
            return
        self._poses_callbacks(CameraPoses(self.cam_id, timestamp, poses, straightened=self.models_straight))

    # ── CameraSource ───────────────────────────────────────────────────

    def update(self, now: float) -> None:
        """The parts' readings and verdicts at `now` (perf_counter), and the camera's from them, on the app's tick: the
        video and the depth against `requested_fps`, the IMU against the correction, the link against the user's."""
        self.video.update(now, self.fps)
        if self.depth_meter is not None:
            self.depth_meter.update(now, self.fps)
        self._check_mount()
        link_used: str = self._link_used
        self.parts.update(self.running, f'on {link_used}, not {self.link.name}'
                          if link_used and link_used != self.link.name else '')

    def status(self) -> CameraStatus:
        return self.parts.status

    def add_frame_callback(self, callback: CameraFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_tracklet_callback(self, callback: CameraTrackletCallback) -> None:
        self._tracklet_callbacks.add_callback(callback)

    # ── The two-model chain's poses ────────────────────────────────────

    def add_poses_callback(self, callback: CameraPosesCallback) -> None:
        """Each frame's poses, empty with nobody in it, of a frame whose poses were lost the last players missing."""
        self._poses_callbacks.add_callback(callback)

    def add_masks_callback(self, callback: CameraMasksCallback) -> None:
        """Each frame's player masks, with YOLO26N_SEG: one for each frame the detector ran on."""
        self._masks_callbacks.add_callback(callback)
