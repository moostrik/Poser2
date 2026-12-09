"""PcPerception: hd_trio's perception on the PC, from the uploader's images to the players, the poses and RVM's masks."""

from modules.camera import CameraTrackletCallback, CameraTracklets, StreamMeter, TrackletDictCallback
from modules.tracker import OcSortTracker
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import person, pose, segmentation, crop, BatchUploader, BoxPredictor, Crop, CropStep, Crops, Masks, \
    Perception, PerceptionResult, PersonDetectorModel, PersonSegmenterModel, PlayerSelector, PoseDetectorModel, PoseSetCallback
from modules.utils import Broadcast

from .perception_route import MasksCallback, ResultCallback
from .settings import PerceptionGroup


class PcPerception:
    """The person detector finds the people in each uploaded image, an OC-SORT tracker per camera tracks them, the player
    selector picks `cam_players` a camera; the crop step cuts each player's crops (the pose model's and the
    segmentation's, in one pass, from the same images and boxes) for the pose model and RVM. Takes the uploader's
    tracklets and image sets; hands out the players, the tracklets, the pose sets, the segmentation's crops and RVM's
    masks, one for every image. Each model meters its own stream against `input_fps`, the cameras' rate."""

    def __init__(self, settings: PerceptionGroup, uploader: BatchUploader, num_cams: int, max_players: int, cam_players: int,
                 pose_model: PoseDetectorModel, mask_size: tuple[int, int], input_fps: float) -> None:
        self._camera_tracklets_callbacks: Broadcast[[CameraTracklets]] = Broadcast(name='PC camera tracklets')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='PC results')
        self._masks_callbacks: Broadcast[[Masks]] = Broadcast(name='PC masks')

        self.person_detector = person.PersonDetector(PersonDetectorModel.YOLO26N, settings.person_detector, num_cams, input_fps)
        for i in range(num_cams):
            oc_sort_tracker = OcSortTracker(i)
            self.person_detector.add_detection_callback(oc_sort_tracker.submit_detection)
            oc_sort_tracker.add_tracklet_callback(uploader.submit_tracklets)
        self.player_selector = PlayerSelector(settings.player_selector, num_cams, max_players=cam_players)
        self.pose_detector = pose.PoseDetector(pose_model, settings.pose_detector, max_players, num_cams, input_fps)
        # The segmentation's crops at the cameras' delivered rows: the largest a player can be
        pose_crop = Crop(settings.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector)
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, settings.person_segmenter, max_players,
                                                      mask_size, num_cams, input_fps)
        crops = CropStep(pose_crop, Crop(settings.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        crops.add_set_callback(self.pose_detector.submit)
        self.pose_detector.add_pose_set_callback(crops.set_last_poses)     # a lost player is cut around its last pose
        self.perception = Perception(max_players, crops, self.pose_detector, self.person_detector, BoxPredictor(settings.box_predictor))

        # The player selector's players to perception
        self.player_selector.add_tracklet_callback(self.perception.set_tracklets)
        # The OC-SORT trackers' tracklets come back through the uploader, straightened as the images are, to the player
        # selector and on
        uploader.add_tracklet_callback(self._on_camera_tracklets)
        # The segmentation and the perception frame join read the segmentation's crops, cut from the same images and
        # boxes as the pose model's; every set, so each answers every image
        crops.add_set_callback(self.segmenter.submit, settings.person_segmenter)
        crops.add_finished_set_callback(self._on_crops, settings.person_segmenter)
        self.segmenter.add_segmentation_callback(self._on_masks)
        uploader.add_snapshot_callback(self.perception.submit)

    @property
    def streams(self) -> list[list[StreamMeter]]:
        """Its models' meters by camera: the detections, the poses and the masks."""
        return [self.person_detector.meters, self.pose_detector.meters, self.segmenter.meters]

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        return (Crops, Masks)

    @property
    def track_ids(self) -> list[int]:
        return self.perception.track_ids

    def add_players_callback(self, callback: TrackletDictCallback[None]) -> None:
        """The player selector's players, on its thread."""
        self.player_selector.add_tracklet_callback(callback)

    def add_camera_tracklets_callback(self, callback: CameraTrackletCallback) -> None:
        """The OC-SORT trackers' tracklets, straightened, on the uploader's thread."""
        self._camera_tracklets_callbacks.add_callback(callback)

    def add_cam_tracklets_callback(self, callback: CameraTrackletCallback) -> None:
        """Each camera message as the player selector hands it on, its tracklets named with their player and the camera's
        players: the camera's truth, as a camera that picks its players records it."""
        self.player_selector.add_cam_tracklets_callback(callback)

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        self.perception.add_frames_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        self.perception.add_pose_set_callback(callback)

    def add_result_callback(self, callback: ResultCallback) -> None:
        """The segmentation's crops, on perception's thread, and RVM's masks, on its, one result a camera."""
        self._result_callbacks.add_callback(callback)

    def add_masks_callback(self, callback: MasksCallback) -> None:
        """RVM's masks, on its thread, one a camera."""
        self._masks_callbacks.add_callback(callback)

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
        self.person_detector.stop()
        self.pose_detector.stop()
        self.segmenter.stop()

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's OC-SORT tracklets, on the uploader's thread, to the player selector, which updates at their capture
        time once they have reached its queue, and on."""
        self.player_selector.submit_cam_tracklets(cam_tracklets)
        self.player_selector.update(cam_tracklets.timestamp)
        self._camera_tracklets_callbacks(cam_tracklets)

    def _on_crops(self, poses: FrameDict | None, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The segmentation's crops, written, one result a camera."""
        for result in Crops.by_camera(poses, crops, timestamps):
            self._result_callbacks(result)

    def _on_masks(self, poses: FrameDict | None, masks: segmentation.ImageDict, timestamps: dict[int, float]) -> None:
        """RVM's set, one result a camera."""
        for result in Masks.by_camera(poses, masks, timestamps):
            self._result_callbacks(result)
            self._masks_callbacks(result)
