"""PcPerception: low_flow's perception on the PC (`device` PC), from the uploader's images to the players, the poses and
RVM's masks."""

import time

from modules.camera import CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback
from modules.tracker import PerCamTracker, OcSortTracker, PlayerGates, player_gates
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import pose, person, segmentation, CropExtractor, Masks, Perception, \
    PerceptionResult, PersonDetectorModel, PersonSegmenterModel, PoseDetectorModel, PoseSetCallback, SerialUploader
from modules.utils import Broadcast

from .perception_readout import update_readout
from .perception_route import AskedCallback, ResultCallback
from .settings import PerceptionGroup


class PcPerception:
    """The camera's YOLO26n finds the people in each image, OC-SORT tracks them per camera, the tracker picks the
    players, the crop step cuts each player's crops, RTMPose finds the poses and RVM the masks, at `rows`, the
    cameras' delivered rows: the largest a player can be. Takes the uploader's tracklets and image sets; hands out the
    players, the pose sets and RVM's masks (`Masks`), and per image whether its masks come. Its readout: the tracker's
    players, each camera's pose sets on the pose model's turns and each camera's masks on RVM's, an image without a
    player answered at once, against `requested_fps`, each output's divided by its model's `interval`."""

    def __init__(self, settings: PerceptionGroup, uploader: SerialUploader, num_cams: int, max_players: int,
                 rows: int, requested_fps: float) -> None:
        self.settings: PerceptionGroup = settings
        self.requested_fps: float = requested_fps
        settings.camera_person_detector.set_inactive()
        settings.camera_pose_crop.set_inactive()
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='PC players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='PC results')
        self._asked_callbacks: Broadcast[[int, float, bool]] = Broadcast(name='PC asked')
        self._player_meters: list[StreamMeter] = [StreamMeter(settings.players, 'players')]     # the tracker's, of every camera
        self._pose_meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in range(num_cams)]
        self._mask_meters: list[StreamMeter] = [StreamMeter(settings.masks, 'masks') for _ in range(num_cams)]

        self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, settings.person_detector, settings.person_detector_runner)     # the OAK4's
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(uploader.submit_tracklets)
        self.tracker = PerCamTracker(settings.tracker, num_cams, max_players)
        uploader.add_tracklet_callback(self.tracker.submit_cam_tracklets)
        uploader.add_tracklet_callback(self._on_tracklets)
        self.tracker.add_tracklet_callback(self._on_players)
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, settings.person_segmenter, settings.person_segmenter_runner,
                                                      max_players, segmentation.crop_size(rows))
        self.pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, settings.pose_detector, settings.pose_detector_runner, max_players)
        # Each crop is cut at its model's input size: one antialiased resample from the camera frame
        self.crops = CropExtractor((settings.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector),
                                   (settings.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.pose_detector.add_pose_set_callback(self.crops.set_last_poses)     # a lost player is cut around its last pose
        self.crops.add_image_callback(self.segmenter.submit, settings.person_segmenter)
        # The crop step, on perception's thread, says which images' masks come
        self.crops.add_asked_callback(self._on_masks_asked, settings.person_segmenter)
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
        """The tracker's players, on its thread, after perception has them."""
        self._players_callbacks.add_callback(callback)

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        self.perception.add_frames_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        self.perception.add_pose_set_callback(callback)

    def add_result_callback(self, callback: ResultCallback) -> None:
        """RVM's masks, one result a camera, on its thread."""
        self._result_callbacks.add_callback(callback)

    def add_asked_callback(self, callback: AskedCallback) -> None:
        """Per camera image, on perception's thread, whether RVM's masks come for it, so a frame without a player does
        not wait."""
        self._asked_callbacks.add_callback(callback)

    def gates(self) -> PlayerGates:
        return player_gates(self.settings.tracker)

    def update(self, now: float) -> None:
        settings: PerceptionGroup = self.settings
        update_readout(self._player_meters, now, self.requested_fps)
        update_readout(self._pose_meters, now, self.requested_fps / settings.pose_detector_runner.interval)
        update_readout(self._mask_meters, now, self.requested_fps / settings.person_segmenter_runner.interval)

    def start(self) -> None:
        """The models before perception, the tracker last: each stage's inputs come once it runs."""
        self.person_detector.start()
        self.pose_detector.start()
        self.segmenter.start()
        self.perception.start()
        self.tracker.start()

    def stop(self) -> None:
        self.perception.stop()
        self.tracker.stop()
        self.pose_detector.stop()
        self.segmenter.stop()
        self.person_detector.stop()

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets, on the uploader's thread: the tracker's update at their capture time, once they have
        reached its queue."""
        self.tracker.update(cam_tracklets.timestamp)

    def _on_players(self, players: TrackletDict[None]) -> None:
        """The tracker's players: to perception and on; metered at the newest capture among them, none without one."""
        self._player_meters[0].add(time.perf_counter(), max((p.timestamp for p in players.values()), default=None))
        self.perception.set_tracklets(players)
        self._players_callbacks(players)

    def _on_pose_set(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        now: float = time.perf_counter()
        for cam_id, timestamp in timestamps.items():
            self._pose_meters[cam_id].add(now, timestamp)

    def _on_masks_asked(self, timestamp: float, cam_id: int, asked: FrameDict | None) -> None:
        """An image's ask, None off RVM's turn: a turn whose masks do not come is answered now, without latency."""
        coming: bool = bool(asked) and self.segmenter.settings.enabled
        if asked is not None and not coming:
            self._mask_meters[cam_id].add(time.perf_counter())
        self._asked_callbacks(cam_id, timestamp, coming)

    def _on_masks(self, poses: FrameDict, masks: segmentation.ImageDict) -> None:
        now: float = time.perf_counter()
        for result in Masks.by_camera(poses, masks):
            self._mask_meters[result.cam_id].add(now, result.timestamp)
            self._result_callbacks(result)
