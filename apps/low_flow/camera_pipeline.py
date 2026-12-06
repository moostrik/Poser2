"""LowFlowCameraPipeline: what low_flow runs on each OAK4 when its perception is on the camera (`device` CAMERA): the
players found and tracked, the players posed on the camera, and each frame's player masks."""

import depthai as dai
from numpy import ndarray

from modules.camera import CameraMasks, CameraMasksCallback, CameraPose, CameraPoses, CameraPosesCallback
from modules.camera.oak4 import CameraPersonDetectorSettings, CameraPoseCropSettings, DepthFrames, DetectorControl, \
    PlayerMasksReceiver, PoseCropControl, PoseGatherReceiver, SlotJoinReceiver, TrackletEmit, MODELS, RTMPOSE_L_ARCHIVE, \
    YOLO26N_SEG_ARCHIVE, add_detector, add_nms, add_player_masks, add_pose_crop, add_pose_gather, add_pose_model, \
    add_tracker, output_queue
from modules.perception import PoseDetectorModel
from modules.utils import Broadcast, DropWarning


class LowFlowCameraPipeline:
    """A `CameraPipeline` for one OAK4: YOLO26n-seg on the models' copy, the suppression and the tracker on its boxes;
    the pose crop picks up to `max_players` players by the gates of `crop`, RTMPose-l finds each one's points and the
    gather puts them into the frame, back to the crop for a lost player's box; the detector's mask of each frame
    labeled with the players' slots. The archives are read from `MODELS`, the detector's thresholds from `detector`.
    Each frame's poses go to `add_poses_callback`, its masks to `add_masks_callback`."""

    pose_model: PoseDetectorModel = PoseDetectorModel.RTMPOSE_L     # RTMPOSE_L_ARCHIVE's network: its crops at its input's size

    def __init__(self, cam_id: int, detector: CameraPersonDetectorSettings, crop: CameraPoseCropSettings,
                 max_players: int) -> None:
        self.cam_id: int = cam_id
        self.detector: CameraPersonDetectorSettings = detector
        self.crop: CameraPoseCropSettings = crop
        self.max_players: int = max_players
        stage: str = f'Camera {cam_id}'
        self.tracklet_drops: DropWarning = DropWarning(stage, 'tracklets')
        self.crop_drops: DropWarning = DropWarning(stage, 'crops')
        self.pose_drops: DropWarning = DropWarning(stage, 'poses')
        self.mask_drops: DropWarning = DropWarning(stage, 'masks')
        self._poses_callbacks: Broadcast[[CameraPoses]] = Broadcast(name='OAK4 poses')
        self._masks_callbacks: Broadcast[[CameraMasks]] = Broadcast(name='OAK4 masks')
        self._open: bool = False            # the device is open: poses and masks go out
        # Made at each open, closed with the device
        self.slot_join: SlotJoinReceiver | None = None
        self.pose_gather: PoseGatherReceiver | None = None
        self.player_masks: PlayerMasksReceiver | None = None
        self._queues: list[dai.MessageQueue] = []
        self._detector_control: DetectorControl | None = None
        self._crop_control: PoseCropControl | None = None

    def open(self, pipeline: dai.Pipeline, models: dai.Node.Output, fps: float, clock_offset: float,
             emit_tracklets: TrackletEmit, depth: DepthFrames | None) -> None:
        detection: dai.node.DetectionNetwork = add_detector(pipeline, models,
                                                            dai.NNArchive(MODELS / YOLO26N_SEG_ARCHIVE), self.detector)
        nms = add_nms(pipeline, detection.out, self.detector.overlap)
        tracklets: dai.Node.Output = add_tracker(pipeline, detection.passthrough, nms.kept, fps)
        crop = add_pose_crop(pipeline, models, tracklets, MODELS / RTMPOSE_L_ARCHIVE, self.cam_id, self.max_players)
        points: dai.Node.Output = add_pose_model(pipeline, crop.pictures, MODELS / RTMPOSE_L_ARCHIVE)
        poses: dai.Node.Output = add_pose_gather(pipeline, crop.crops, points)
        poses.link(crop.last_poses)
        masks: dai.Node.Output = add_player_masks(pipeline, nms.grouped, tracklets, crop.crops)

        self.slot_join = SlotJoinReceiver(self.cam_id, self.tracklet_drops, self.crop_drops, emit_tracklets,
                                          clock_offset)
        self.pose_gather = PoseGatherReceiver(self.cam_id, self.pose_drops, self._emit_poses, clock_offset)
        self.player_masks = PlayerMasksReceiver(self.cam_id, self.mask_drops, self._emit_masks, clock_offset)
        self._queues = [output_queue(tracklets, self.slot_join.tracklets), output_queue(crop.crops, self.slot_join.crops),
                        output_queue(poses, self.pose_gather.poses), output_queue(masks, self.player_masks.masks)]
        self._detector_control = DetectorControl(self.detector, detection.detectionParser.inputConfig.createInputQueue(),
                                                 nms.settings.createInputQueue())
        self._crop_control = PoseCropControl(self.crop, crop.settings.createInputQueue())
        self._open = True

    def video(self, timestamp: float) -> None:
        pose_gather: PoseGatherReceiver | None = self.pose_gather
        if pose_gather is not None:
            pose_gather.video(timestamp)

    def close(self) -> None:
        self._open = False
        if self._detector_control is not None:
            self._detector_control.close()
            self._detector_control = None
        if self._crop_control is not None:
            self._crop_control.close()
            self._crop_control = None
        for queue in self._queues:
            queue.close()
        self._queues.clear()
        if self.slot_join is not None:
            self.slot_join.close()
        self.slot_join = None
        self.pose_gather = None
        self.player_masks = None

    def add_poses_callback(self, callback: CameraPosesCallback) -> None:
        """Each frame's poses, empty with nobody in it, of a frame whose poses were lost the last players missing."""
        self._poses_callbacks.add_callback(callback)

    def add_masks_callback(self, callback: CameraMasksCallback) -> None:
        """Each frame's player masks: one for each frame the detector ran on."""
        self._masks_callbacks.add_callback(callback)

    def _emit_poses(self, poses: list[CameraPose], timestamp: float) -> None:
        if self._open:
            self._poses_callbacks(CameraPoses(self.cam_id, timestamp, poses, straightened=True))

    def _emit_masks(self, timestamp: float, image: ndarray | None, slots: frozenset[int]) -> None:
        if self._open:
            self._masks_callbacks(CameraMasks(self.cam_id, timestamp, image, slots, straightened=True))
