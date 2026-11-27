"""One OAK4 camera on depthai 3 (https://docs.luxonis.com/software-v3/depthai), as a `CameraSource`: its frames,
its depth, its tracklets with the keypoints of its model chain, and its readings (OAK4.md)."""

import logging
import math
import time
from dataclasses import replace
from pathlib import Path
from threading import Thread, Event
from typing import cast

import depthai as dai
from numpy import ndarray

from .. import CameraResolution, CameraFrame, DepthAlignment, FrameReadings, RigCameraReadings, CameraTracklet, CameraTracklets, FrameType, CameraFrameCallback, \
    TrackletCallback, TiltCorrection, Reprojection, ModelChain
from ..geometry import MountConfig, MountReadout, delivered_height, rectilinear_field, frame_summary, lens_report, \
    calibrated_orientation, require_resolution
from ..oak_device import capture_time, smoothed_latency, read_lens_calibration, imu_rotation_to_camera, \
    log_connected_sensors, TRACKING_STATUS, IrLightControl, set_fields, has_ir_lights
from modules.utils import Broadcast, FPS, Rect

from .control import DepthControl, Oak4SensorControl
from .device import get_device_list, find_device, link_name, link_resolution, log_platform, CameraLink
from .imu import IMU_BOARD_ROLL
from .messages import packed_nv12
from .models import model_archives, tracklet_keypoints, keypoints_in_frame
from .sensor import SENSOR_SOCKET, requested_size, DepthModel
from .pipeline import add_camera, build_pipeline, check_placement, delivered_size, PipelineOutputs, DEPTH_STREAM, \
    CONFIDENCE_STREAM
from .keypoint_join import KeypointJoin, Box
from .depth_match import DepthMatch
from .settings import Oak4CameraSettings

logger = logging.getLogger(__name__)

QUEUE_SIZE: int = 1         # the newest frame only: a frame the host did not take in time is dropped, not queued
RETRY_INTERVAL: float = 1.0     # s between two tries to find and open the camera
FRAME_TIMEOUT: float = 5.0      # s without a frame while open: the camera is opened again
FIRST_FRAME_GRACE: float = 10.0 # s on top of the timeout for the first frame, while the models load
FRAME_CHECK: float = 0.5        # s between two looks at the time of the last frame


class Camera(Thread):
    """A `CameraSource` on an OAK4: its frames, its depth, the tracklets of its model chain, and its readings."""

    def __init__(self, settings: Oak4CameraSettings, cam_id: int = 0) -> None:
        super().__init__()
        self.stop_event = Event()
        self.running: bool = False
        self._problem: str = ''             # why there are no frames, as logged; '' while they come
        self._last_frame: float = 0.0

        self.cam_id: int = cam_id

        # SETTINGS (reactive)
        self.settings: Oak4CameraSettings = settings

        # FIXED SETTINGS (read from INIT fields once)
        self.device_id: str =           settings.device_id
        self.link: CameraLink =         settings.link
        self.model_path: str =          settings.model_path
        self.fps: float =               settings.fps
        self.color: bool =              settings.color
        self.depth_model: DepthModel =  settings.depth_model
        check_placement(self.color, settings.reprojection_placement)
        for resolution in (settings.resolution, settings.ethernet_resolution):
            require_resolution(self.color, resolution, f'OAK4 {self.device_id}')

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
        self.resolution: CameraResolution = settings.resolution     # until `_take_link` knows the link
        self.frame_height: int = 0
        self.frame_size: tuple[int, int] = (0, 0)
        self._set_resolution(settings.resolution)
        self.model_chain: ModelChain = settings.model_chain
        models = Path(self.model_path)
        pose, detector = model_archives(self.model_chain)
        self.pose_archive: Path | None = models / pose if pose else None
        self.detector_archive: Path | None = models / detector if detector else None
        self.keypoint_join: KeypointJoin | None = KeypointJoin(on_dropped=self._set_dropped_tracklets) if pose and detector else None

        # DEVICE — its pipeline and queues are made in `_open` and closed with it.
        self.device: dai.Device | None = None
        self.pipeline: dai.Pipeline | None = None
        self.queues: list[dai.MessageQueue] = []
        self.control: Oak4SensorControl | None = None
        self.ir_lights: IrLightControl | None = None
        self.depth_control: DepthControl | None = None
        self.depth_match: DepthMatch = DepthMatch()         # the video frames whose depth never came
        self._with_depth: bool = False                      # the open pipeline sends depth
        self.mirror_on_host: bool = False
        self._frame_transformation: dai.ImgTransformation | None = None     # the delivered frame's, for the crops' keypoints

        # FPS
        self.video_fps: FPS = FPS()
        self.tracklet_fps: FPS = FPS()
        self.depth_fps: FPS = FPS()

        # CALLBACKS (run in registration order)
        self._frame_callbacks: Broadcast[[CameraFrame]] = Broadcast(name='OAK4 frame')
        self._tracklet_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='OAK4 tracklets')

        self.mount_readout: MountReadout = MountReadout(self.settings.readings, IMU_BOARD_ROLL)
        self._straighten: Event = Event()           # Straighten pressed, for the camera's thread

        # TILT CORRECTION — the direct frame's lens, read off its first frame.
        self._intrinsics: list[list[float]] | None = None
        # the grey frame comes turned by the device's warp
        self.tilt_correction: TiltCorrection = TiltCorrection(settings.tilt_correction, settings.view_tilt,
                                                              settings.mount if self.color else 0, settings.projection)

        # DEPTH ALIGNMENT — made from the first depth frame and the first video frame's transformation.
        self._video_transformation: dai.ImgTransformation | None = None
        self._alignment: DepthAlignment | None = None

    @property
    def readings(self) -> RigCameraReadings:
        return self.settings.readings

    @property
    def connected(self) -> bool:
        return self.device is not None

    def start(self) -> None:
        self.settings.bind(Oak4CameraSettings.straighten, self._on_straighten)
        super().start()

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()

    def run(self) -> None:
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
        self.settings.unbind(Oak4CameraSettings.straighten, self._on_straighten)
        self._frame_callbacks.clear()
        self._tracklet_callbacks.clear()

    def _watch_frames(self) -> None:
        """Until told to stop, until the frames have stopped (a cable, its power, a crashed device), or until a
        Straighten calibrates the warp anew."""
        while not self.stop_event.wait(FRAME_CHECK):
            if time.perf_counter() - self._last_frame > FRAME_TIMEOUT:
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
        device_list: list[str] = get_device_list(verbose=False)
        if not self.device_id and device_list:
            self.device_id = device_list[0]          # no id in the settings file: the first OAK4 found
            logger.info(f'no device id set: opening the first OAK4 found, {self.device_id} (of {device_list})')
        if not self.device_id:
            self._warn('no OAK4 found (an OAK-D is never opened by this backend)')
            return False
        if self.device_id not in device_list:
            self._warn(f'{self.device_id} NOT AVAILABLE in the OAK4s found: {device_list}')
            return False
        info: dai.DeviceInfo | None = find_device(self.device_id, self.link)
        if info is None:
            self._warn(f'{self.device_id} is gone')
            return False

        self._take_link(info)
        if not self.color:
            self._set_orientation()
            self._log_frame_geometry()
        try:
            self.device = dai.Device(info)
        except Exception as e:
            self._warn(f'{self.device_id} could not open: {e}')
            return False
        lights: list[str] = set_fields(self.settings.ir_lights)
        if lights and not has_ir_lights(self.device):
            logger.error(f'OAK4 {self.device_id}: ir_lights {", ".join(lights)} set on a camera without IR lights; '
                         f'set them back to their defaults. Not trying again')
            self._close()
            self.stop_event.set()
            return False
        try:
            self.pipeline = dai.Pipeline(self.device)
            frames, control = add_camera(self.pipeline, self.fps, self.color, self.resolution, self.mount,
                                         frame_height=self.frame_height)
            outputs: PipelineOutputs = build_pipeline(self.pipeline, frames, control, self.fps, self.color, self.mount,
                                                      pose_archive=self.pose_archive,
                                                      detector_archive=self.detector_archive,
                                                      depth_model=self.depth_model)
            if self.keypoint_join is not None:
                self.keypoint_join.clear()          # the new pipeline numbers its frames anew
            self._setup_queues(outputs)
            self.pipeline.start()
        except Exception as e:                       # the camera is there and refuses the setup: a retry changes nothing
            logger.error(f'{self.device_id} pipeline failed, not trying again: {e}')
            self._close()
            self.stop_event.set()
            return False

        logger.info(f'{self.device_id} OPEN over {info.protocol}')
        self.settings.readings.link = link_name(info.protocol)
        log_platform(self.device, self.device_id)
        log_connected_sensors(self.device, self.device_id)
        self._read_mount_calibration()
        self._last_frame = time.perf_counter() + FIRST_FRAME_GRACE
        self.running = True
        return True

    def _set_resolution(self, resolution: CameraResolution) -> None:
        self.resolution = resolution
        self.frame_height = delivered_height(self.color, resolution, self.mount.fov_h, self.mount.view_tilt, self.mount.lens_fov,
                                             self.mount.lens_center, self.mount.mount)
        self.frame_size = delivered_size(self.color, resolution, self.frame_height)

    def _take_link(self, info: dai.DeviceInfo) -> None:
        """The frame this link carries. A reopen can land on the other link, so the lens read off the
        last frame and the reprojection and depth alignment made from it go too: the next frames bring
        them back."""
        self._set_resolution(link_resolution(info.protocol, self.settings.resolution, self.settings.ethernet_resolution))
        self._intrinsics = None
        self._video_transformation = None
        self._alignment = None
        self._update_correction(math.nan, math.nan)

    def _set_orientation(self) -> None:
        """The tilt and roll the grey frame's device warp undoes, for this open: the calibration Straighten wrote, the
        roll less `roll_offset` and the mount (`calibrated_orientation`), into the readings as what the straight image
        is corrected for. With `tilt_correction` off, `view_tilt` and roll 0, nothing corrected."""
        readings: RigCameraReadings = self.settings.readings
        if not self.settings.tilt_correction:
            self.mount = replace(self.mount, tilt=self.mount.view_tilt, roll=0.0)
            readings.tilt_corrected = readings.roll_corrected = math.nan
            return
        tilt, roll = calibrated_orientation(self.settings.tilt_calibrated, self.settings.roll_calibrated,
                                            readings.roll_offset, self.mount.mount)
        logger.info(f'{self.device_id} grey warp from its calibration: tilt {tilt:+.2f}, roll {roll:+.2f}')
        self.mount = replace(self.mount, tilt=tilt, roll=roll)
        readings.tilt_corrected = tilt
        readings.roll_corrected = roll

    def _on_straighten(self, value=None) -> None:
        """Straighten pressed, on the panel's thread: the camera's thread calibrates (`_calibrate`)."""
        self._straighten.set()

    def _calibrate(self) -> bool:
        """Straighten, on the camera's thread: the IMU's raw reading into the calibration, for the reopen that
        follows; False, logged, where no device warp takes it."""
        if self.color:
            logger.info(f'{self.device_id} Straighten does nothing: the color frame is straightened on the PC (HOST)')
            return False
        if not self.settings.tilt_correction:
            logger.info(f'{self.device_id} Straighten does nothing with tilt_correction off')
            return False
        tilt, roll = self.mount_readout.tilt, self.mount_readout.roll
        if math.isnan(tilt) or math.isnan(roll):
            logger.warning(f'{self.device_id} Straighten: no IMU reading, nothing calibrated')
            return False
        self.settings.tilt_calibrated = tilt
        self.settings.roll_calibrated = roll
        logger.info(f'{self.device_id} Straighten: calibrated at tilt {tilt:+.2f}, roll {roll:+.2f}; reopening')
        return True

    def _update_correction(self, tilt: float, roll: float) -> None:
        """The tilt correction for a reading, and into the readings what it corrects for."""
        self.tilt_correction.update(tilt, roll, self._intrinsics, self.frame_size)
        self.settings.readings.tilt_corrected = self.tilt_correction.tilt
        self.settings.readings.roll_corrected = self.tilt_correction.roll

    def _close(self) -> None:
        self.running = False
        if self.control is not None:
            self.control.close()
            self.control = None
        if self.ir_lights is not None:
            self.ir_lights.close()
            self.ir_lights = None
        if self.depth_control is not None:
            self.depth_control.close()
            self.depth_control = None
        self._with_depth = False
        self.depth_match.clear()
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

        readings: RigCameraReadings = self.settings.readings        # they update on a frame, and none come now
        readings.video_fps = readings.video_min_fps = readings.video_latency = 0.0
        readings.tracker_fps = readings.tracker_latency = readings.depth_fps = readings.depth_latency = 0.0
        readings.cpu = readings.memory = readings.temperature = 0.0
        readings.link = ''
        readings.tracklets = 0

    def _setup_queues(self, outputs: PipelineOutputs) -> None:
        """The host's ends of the pipeline: the frames every camera has, the tracklets with a model,
        the depth with a depth model, the IMU, the camera's load, the sensor controls."""
        self.mirror_on_host = outputs.mirror_on_host
        video: dai.MessageQueue = outputs.video.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        video.addCallback(self._video_callback)
        self.queues.append(video)
        if outputs.tracklets is not None:
            tracklets: dai.MessageQueue = outputs.tracklets.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            tracklets.addCallback(self._tracker_callback)
            self.queues.append(tracklets)
        if outputs.poses is not None:
            poses: dai.MessageQueue = outputs.poses.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            poses.addCallback(self._poses_callback)
            self.queues.append(poses)
        if outputs.depth is not None:
            depth: dai.MessageQueue = outputs.depth.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
            depth.addCallback(self._depth_callback)
            self.queues.append(depth)
            self._with_depth = True
        imu: dai.MessageQueue = outputs.imu.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        imu.addCallback(self._imu_callback)
        self.queues.append(imu)
        system: dai.MessageQueue = outputs.system.createOutputQueue(maxSize=QUEUE_SIZE, blocking=False)
        system.addCallback(self._system_callback)
        self.queues.append(system)
        control: dai.InputQueue = outputs.control.createInputQueue()
        assert self.device is not None
        self.control = Oak4SensorControl(self.settings.sensor, self.settings.color_sensor, control)
        self.ir_lights = IrLightControl(self.settings.ir_lights, self.device)
        if outputs.depth_config is not None:
            self.depth_control = DepthControl(self.settings.depth, outputs.depth_config.createInputQueue())

    def _log_frame_geometry(self) -> None:
        """The window the grey frame's warp delivers and where the sensor covers it, pure geometry
        from the settings file, logged so a rig check reads the horizon row off the log."""
        src: tuple[int, int] = requested_size(self.color, self.resolution)
        logger.info(f'{self.device_id} {frame_summary(src, self.frame_size, self.mount)}')

    def _read_mount_calibration(self) -> None:
        """One-shot at open: what this unit says about its own lens and its IMU's orientation. The
        lens against the settings file's is the grey frame's warp's concern; a color frame brings its own."""
        assert self.device is not None
        src: tuple[int, int] = requested_size(self.color, self.resolution)
        lens = None if self.color else read_lens_calibration(self.device, SENSOR_SOCKET, src, self.device_id)
        if lens is not None:
            logger.info(f'{self.device_id} {lens_report(self.settings.readings, lens, src, self.mount)}')
        self.mount_readout.imu_rotation = imu_rotation_to_camera(self.device, SENSOR_SOCKET, self.device_id)

    # ── The queues' callbacks: the hand-over to the contract ───────────

    def _video_callback(self, name: str, msg: dai.ImgFrame) -> None:
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg)
        self._last_frame = arrival
        if self._problem:
            logger.info(f'{self.device_id} delivers frames again')
            self._problem = ''
        readings: RigCameraReadings = self.settings.readings
        readings.video_latency = smoothed_latency(readings.video_latency, msg)
        self.video_fps.processed()
        readings.video_fps = self.video_fps.get_rate_average()
        readings.video_min_fps = self.video_fps.get_rate_minimum()
        if self.control is not None:
            self.control.readback(msg)
        if self.keypoint_join is not None:
            self._frame_transformation = msg.getTransformation()
        if self._video_transformation is None:
            self._video_transformation = msg.getTransformation()
        if msg.getType() == dai.ImgFrame.Type.NV12:
            if self._intrinsics is None:
                intrinsics: list[list[float]] = cast(list[list[float]], msg.getTransformation().getIntrinsicMatrix())
                self._intrinsics = intrinsics
                self.settings.readings.fov_factory = rectilinear_field(intrinsics[0][0], intrinsics[0][2], self.frame_size[0])
                logger.info(f'{self.device_id} delivered lens: {intrinsics}, field {self.settings.readings.fov_factory:.1f} deg')
            self._emit_frame(FrameType.VIDEO, packed_nv12(msg), timestamp, arrival, nv12=True, readings=self._frame_readings(msg))
        else:
            self._emit_frame(FrameType.VIDEO, msg.getCvFrame(), timestamp, arrival, readings=self._frame_readings(msg))
        if self._with_depth:
            readings.dropped_depth = self.depth_match.video(timestamp)

    def _frame_readings(self, msg: dai.ImgFrame) -> FrameReadings:
        """The IMU's latest tilt and roll, and the exposure (µs) and ISO this frame was taken with."""
        readings: RigCameraReadings = self.settings.readings
        return FrameReadings(readings.tilt_measured, readings.roll_measured,
                             int(msg.getExposureTime().total_seconds() * 1000000), msg.getSensitivity())

    def _depth_callback(self, name: str, group: dai.MessageGroup) -> None:
        """The hand-over of the depth: uint16 millimeters on the left camera's view with its confidence,
        one message group of the two, and the capture time of the video frame taken with it (the sensors
        end their exposures together). Until a video frame has said where depth lands in it, there is
        nothing to put it on."""
        arrival: float = time.perf_counter()
        msg: dai.ImgFrame = cast(dai.ImgFrame, group[DEPTH_STREAM])
        confidence: dai.ImgFrame = cast(dai.ImgFrame, group[CONFIDENCE_STREAM])
        timestamp: float = capture_time(msg)
        readings: RigCameraReadings = self.settings.readings
        readings.depth_latency = smoothed_latency(readings.depth_latency, msg)
        self.depth_fps.processed()
        readings.depth_fps = self.depth_fps.get_rate_average()
        alignment: DepthAlignment | None = self._depth_alignment(msg)
        if alignment is None:
            return                  # its video frame counts as one without depth
        self._emit_frame(FrameType.DEPTH, msg.getFrame().copy(), timestamp, arrival, alignment=alignment,
                         confidence=confidence.getFrame().copy())
        readings.dropped_depth = self.depth_match.depth(timestamp)

    def _depth_alignment(self, msg: dai.ImgFrame) -> DepthAlignment | None:
        """Where this camera's depth lands in its video frames, made once from the calibration the
        frames' transformations carry; None until a video frame has come with its lens."""
        if self._alignment is None and self._video_transformation is not None and self._intrinsics is not None:
            depth: dai.ImgTransformation = msg.getTransformation()
            to_color = depth.getExtrinsicsTransformationMatrixTo(self._video_transformation, False, dai.LengthUnit.METER)
            self._alignment = DepthAlignment(depth.getIntrinsicMatrix(), self._intrinsics, self.frame_size, [list(row) for row in to_color])
            logger.info(f'{self.device_id} depth {msg.getWidth()}x{msg.getHeight()} to the frames: '
                        f'{[round(v, 4) for v in (row[3] for row in to_color[:3])]} m')
        return self._alignment

    def _tracklet(self, tracklet: dai.Tracklet, keypoints: ndarray | None, timestamp: float) -> CameraTracklet:
        """One device tracklet as the contract's, in the frame as delivered: the uploader straightens and mirrors it
        with its frame."""
        roi = Rect(tracklet.roi.x, tracklet.roi.y, tracklet.roi.width, tracklet.roi.height)
        return CameraTracklet(cam_id=self.cam_id, id=tracklet.id, status=TRACKING_STATUS[tracklet.status], roi=roi,
                              age=tracklet.age, timestamp=timestamp, keypoints=keypoints)

    def _tracker_callback(self, name: str, msg: dai.Tracklets) -> None:
        """The hand-over of the device's tracklets: the contract's, with the keypoints the pose model
        found for each, and the capture time of the frame they were found in. In the two-model chain
        the keypoints come with the poses (`_poses_callback`), and the tracklets wait in the join for them."""
        arrival: float = time.perf_counter()
        timestamp: float = capture_time(msg)
        self.settings.readings.tracker_latency = smoothed_latency(self.settings.readings.tracker_latency, msg)
        self.tracklet_fps.processed()
        self.settings.readings.tracker_fps = self.tracklet_fps.get_rate_average()
        one_model: bool = self.keypoint_join is None
        tracklets: list[CameraTracklet] = [
            self._tracklet(t, tracklet_keypoints(t.srcImgDetection) if one_model else None, timestamp)
            for t in msg.tracklets]
        self.settings.readings.tracklets = len(tracklets)
        if self.keypoint_join is None:
            self._emit_tracklets(tracklets, timestamp, arrival)
            return
        boxes: list[Box] = [(t.srcImgDetection.xmin, t.srcImgDetection.ymin, t.srcImgDetection.xmax,
                             t.srcImgDetection.ymax) for t in msg.tracklets]
        for frame_time, joined in self.keypoint_join.put_tracklets(msg.getSequenceNum(), timestamp, tracklets, boxes):
            self._emit_tracklets(joined, frame_time, arrival)

    def _poses_callback(self, name: str, msg) -> None:
        """The two-model chain's poses: depthai-nodes' `GatheredData`, the players' detections of one
        frame (`reference_data`) with one keypoint message per player (`items`, in the same order),
        each remapped from its crop into the delivered frame."""
        if self.keypoint_join is None:
            return
        arrival: float = time.perf_counter()
        detections = msg.reference_data
        boxes: list[Box] = [(d.xmin, d.ymin, d.xmax, d.ymax) for d in detections.detections]
        keypoints = [keypoints_in_frame(item, self._frame_transformation) for item in msg.items]
        if len(keypoints) != len(boxes):
            logger.debug(f'{self.device_id} frame {detections.getSequenceNum()}: {len(keypoints)} poses for {len(boxes)} players')
            keypoints = (keypoints + [None] * len(boxes))[:len(boxes)]
        for frame_time, joined in self.keypoint_join.put_keypoints(detections.getSequenceNum(), capture_time(detections),
                                                                   boxes, keypoints):
            self._emit_tracklets(joined, frame_time, arrival)

    def _set_dropped_tracklets(self, dropped: int) -> None:
        """The join's drop count, into the readings; called under the join's lock."""
        self.settings.readings.dropped_tracklets = dropped

    def _system_callback(self, name: str, msg: dai.SystemInformationRVC4) -> None:
        readings: RigCameraReadings = self.settings.readings
        readings.cpu = msg.cpuAvgUsage.average * 100.0
        readings.memory = msg.ddrMemoryUsage.used / msg.ddrMemoryUsage.total * 100.0
        readings.temperature = msg.chipTemperature.average

    def _imu_callback(self, name: str, msg: dai.IMUData) -> None:
        tilt: float | None = self.mount_readout.update(
            [(p.acceleroMeter.x, p.acceleroMeter.y, p.acceleroMeter.z) for p in msg.packets])
        if tilt is not None and self.color:         # the grey frame is straightened by its device warp
            self._update_correction(tilt, self.settings.readings.roll_measured)

    def _emit_frame(self, kind: FrameType, image: ndarray, timestamp: float, arrival: float, nv12: bool = False,
                    readings: FrameReadings | None = None, alignment: DepthAlignment | None = None,
                    confidence: ndarray | None = None) -> None:
        """The hand-over: the frame, with its capture time (`capture_time`) and its arrival, goes to every callback;
        none after `stop()`."""
        if not self.running:
            return
        self._frame_callbacks(CameraFrame(cam_id=self.cam_id, kind=kind, image=image, timestamp=timestamp,
                                         nv12=nv12, mirror=self.mirror_on_host, reprojection=self._reprojection(),
                                         readings=readings,
                                         intrinsics=self._intrinsics, alignment=alignment, arrival=arrival,
                                         confidence=confidence))

    def _reprojection(self) -> Reprojection | None:
        """The tilt correction's reprojection: through the mount for the color frame, as the device's warp turns the
        grey one."""
        return self.tilt_correction.reprojection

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
