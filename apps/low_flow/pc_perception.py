"""PcPerception: low_flow's perception on the PC (`device` PC), from the uploader's images to the players, the poses and
RVM's masks."""

import time

from modules.camera import update_readout, CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback
from modules.tracker import OcSortTracker
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import pose, person, segmentation, Crop, CropStep, Masks, Perception, \
    PerceptionResult, PersonDetectorModel, PersonSegmenterModel, PlayerGates, PlayerSelector, PoseDetectorModel, \
    PoseSetCallback, SerialUploader, player_gates
from modules.utils import Broadcast

from .perception_route import ResultCallback
from .settings import PcPerceptionSettings


class PcPerception:
    """The camera's YOLO26n finds the people in each image, OC-SORT tracks them per camera, the player selector picks the
    players, the crop step cuts each player's crops, RTMPose finds the poses and RVM the masks, at `rows`, the
    cameras' delivered rows: the largest a player can be. Takes the uploader's tracklets and image sets; hands out the
    players, the pose sets and RVM's masks (`Masks`), one for every image. Its readout: the player selector's players, each
    camera's pose sets and masks on their model's turns, against `requested_fps` divided by the model's `interval`; the
    masks gray while RVM is off."""

    def __init__(self, settings: PcPerceptionSettings, uploader: SerialUploader, num_cams: int, max_players: int,
                 rows: int, requested_fps: float) -> None:
        self.settings: PcPerceptionSettings = settings
        self.requested_fps: float = requested_fps
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='PC players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='PC results')
        self._player_meters: list[StreamMeter] = [StreamMeter(settings.players, 'players')]     # the player selector's, of every camera
        self._pose_meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in range(num_cams)]
        self._mask_meters: list[StreamMeter] = [StreamMeter(settings.masks, 'masks') for _ in range(num_cams)]

        self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, settings.person_detector,
                                                     num_cams)     # the OAK4's
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(uploader.submit_tracklets)
        self.player_selector = PlayerSelector(settings.player_selector, num_cams, max_players)
        uploader.add_tracklet_callback(self.player_selector.submit_cam_tracklets)
        uploader.add_tracklet_callback(self._on_tracklets)
        self.player_selector.add_tracklet_callback(self._on_players)
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, settings.person_segmenter,
                                                      max_players, segmentation.crop_size(rows))
        self.pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, settings.pose_detector, max_players)
        self.aspect_ratio: float = self.pose_detector.card.aspect_ratio     # the pose model's input: the box of the poses' points
        # Each crop is cut at its model's input size: one antialiased resample from the camera frame
        self.crops = CropStep(Crop(settings.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector),
                              Crop(settings.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.pose_detector.add_pose_set_callback(self.crops.set_last_poses)     # a lost player is cut around its last pose
        self.crops.add_set_callback(self.segmenter.submit, settings.person_segmenter)     # every set: RVM answers each image
        self.segmenter.add_segmentation_callback(self._on_masks)
        self.perception = Perception(max_players, self.crops, self.pose_detector, self.person_detector)
        self.perception.add_pose_set_callback(self._on_pose_set)
        uploader.add_snapshot_callback(self.perception.submit)

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        return (Masks,)

    @property
    def track_ids(self) -> list[int]:
        return self.perception.track_ids

    def add_players_callback(self, callback: TrackletDictCallback[None]) -> None:
        """The player selector's players, on its thread, after perception has them."""
        self._players_callbacks.add_callback(callback)

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        self.perception.add_frames_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        self.perception.add_pose_set_callback(callback)

    def add_result_callback(self, callback: ResultCallback) -> None:
        """RVM's masks, one result for every image, on its thread."""
        self._result_callbacks.add_callback(callback)

    def gates(self) -> PlayerGates:
        return player_gates(self.settings.player_selector)

    def update(self, now: float) -> None:
        settings: PcPerceptionSettings = self.settings
        update_readout(self._player_meters, now, self.requested_fps)
        update_readout(self._pose_meters, now, self.requested_fps / settings.pose_detector.runner.interval)
        masks_fps: float = self.requested_fps / settings.person_segmenter.runner.interval if settings.person_segmenter.enabled else 0.0
        update_readout(self._mask_meters, now, masks_fps)

    def start(self) -> None:
        """The models before perception, the player selector last: each stage's inputs come once it runs."""
        self.person_detector.start()
        self.pose_detector.start()
        self.segmenter.start()
        self.perception.start()
        self.player_selector.start()

    def wait_ready(self) -> None:
        self.person_detector.wait_ready()
        self.pose_detector.wait_ready()
        self.segmenter.wait_ready()

    def stop(self) -> None:
        self.perception.stop()
        self.player_selector.stop()
        self.pose_detector.stop()
        self.segmenter.stop()
        self.person_detector.stop()

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets, on the uploader's thread: the player selector's update at their capture time, once they have
        reached its queue."""
        self.player_selector.update(cam_tracklets.timestamp)

    def _on_players(self, players: TrackletDict[None]) -> None:
        """The player selector's players: to perception and on; metered at the newest capture among them, none without one."""
        self._player_meters[0].add(time.perf_counter(), max((p.timestamp for p in players.values()), default=None))
        self.perception.set_tracklets(players)
        self._players_callbacks(players)

    def _on_pose_set(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        """A pose set, metered where the pose model ran."""
        if poses is None:
            return
        now: float = time.perf_counter()
        for cam_id, timestamp in timestamps.items():
            self._pose_meters[cam_id].add(now, timestamp)

    def _on_masks(self, poses: FrameDict | None, masks: segmentation.ImageDict, timestamps: dict[int, float]) -> None:
        """RVM's set, one result a camera, metered where it ran."""
        now: float = time.perf_counter()
        for result in Masks.by_camera(poses, masks, timestamps):
            if result.masks is not None:
                self._mask_meters[result.cam_id].add(now, result.timestamp)
            self._result_callbacks(result)
