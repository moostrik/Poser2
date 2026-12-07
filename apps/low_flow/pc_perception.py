"""PcPerception: low_flow's perception on the PC (`device` PC), from the uploader's images to the players, the poses and
RVM's masks."""

from modules.camera import CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback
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
    players, the pose sets and RVM's masks (`Masks`), one for every image. Each model meters its own stream against
    `requested_fps`, the cameras' rate."""

    def __init__(self, settings: PcPerceptionSettings, uploader: SerialUploader, num_cams: int, max_players: int,
                 rows: int, requested_fps: float) -> None:
        self.settings: PcPerceptionSettings = settings
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='PC players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='PC results')

        self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, settings.person_detector,
                                                     num_cams, requested_fps)     # the OAK4's
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(uploader.submit_tracklets)
        self.player_selector = PlayerSelector(settings.player_selector, num_cams, max_players)
        uploader.add_tracklet_callback(self.player_selector.submit_cam_tracklets)
        uploader.add_tracklet_callback(self._on_tracklets)
        self.player_selector.add_tracklet_callback(self._on_players)
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, settings.person_segmenter,
                                                      max_players, segmentation.crop_size(rows), num_cams, requested_fps)
        self.pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, settings.pose_detector, max_players,
                                               num_cams, requested_fps)
        self.aspect_ratio: float = self.pose_detector.card.aspect_ratio     # the pose model's input: the box of the poses' points
        # Each crop is cut at its model's input size: one antialiased resample from the camera frame
        self.crops = CropStep(Crop(settings.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector),
                              Crop(settings.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.pose_detector.add_pose_set_callback(self.crops.set_last_poses)     # a lost player is cut around its last pose
        self.crops.add_set_callback(self.segmenter.submit, settings.person_segmenter)     # every set: RVM answers each image
        self.segmenter.add_segmentation_callback(self._on_masks)
        self.perception = Perception(max_players, self.crops, self.pose_detector, self.person_detector)
        uploader.add_snapshot_callback(self.perception.submit)

    @property
    def streams(self) -> list[list[StreamMeter]]:
        """Its models' meters by camera: the detections, the poses and the masks."""
        return [self.person_detector.meters, self.pose_detector.meters, self.segmenter.meters]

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
        """Each model's readout at `now`, on the app's tick."""
        self.person_detector.update(now)
        self.pose_detector.update(now)
        self.segmenter.update(now)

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
        """The player selector's players: to perception and on."""
        self.perception.set_tracklets(players)
        self._players_callbacks(players)

    def _on_masks(self, poses: FrameDict | None, masks: segmentation.ImageDict, timestamps: dict[int, float]) -> None:
        """RVM's set, one result a camera."""
        for result in Masks.by_camera(poses, masks, timestamps):
            self._result_callbacks(result)
