"""CameraPerception: low_flow's perception on the camera (`device` CAMERA), its results taken onto the PC."""

import time
from collections.abc import Sequence

import depthai as dai

from modules.camera import update_readout, CameraMasks, CameraPoses, CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback, replay
from modules.camera.oak4 import Camera, input_size, selector_gates
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import CameraPoseProducer, FrameMasks, PerceptionResult, PlayerGates, PoseSetCallback, SerialUploader
from modules.utils import Broadcast

from .camera_pipeline import LowFlowCameraPipeline
from .perception_route import ResultCallback
from .settings import CameraPerceptionSettings


class CameraPerception:
    """Each camera's pipeline finds the people, tracks them, picks the players and finds their poses and masks; the PC
    takes them as they come, with no tracker of its own: the players from the tracklets the uploader straightened, the
    poses through `CameraPoseProducer`, the masks (`FrameMasks`) for the perception frame join. It makes each camera's
    pipeline (`pipelines`), which the camera takes at its construction, and takes the cameras after (`add_cameras`). In
    a replay it makes no pipelines: the recording's players come as the camera's, its poses and masks as the app hands
    them (`submit_poses`, `submit_masks`), the way the pipelines hand theirs. Its readout: each camera's players, pose
    sets and masks, every frame's, against `requested_fps`."""

    def __init__(self, settings: CameraPerceptionSettings, uploader: SerialUploader, num_cams: int, max_players: int,
                 replaying: bool, requested_fps: float) -> None:
        self.settings: CameraPerceptionSettings = settings
        self.requested_fps: float = requested_fps
        self._uploader: SerialUploader = uploader
        width, height = input_size(dai.NNArchive(LowFlowCameraPipeline.pose_archive))
        self.aspect_ratio: float = width / height       # the pose archive's input: the box of the poses' points, a replay's too
        self._players: dict[int, TrackletDict[None]] = {}      # each camera's newest of its own, on the uploader's thread
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='camera players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='camera results')
        self._player_meters: list[StreamMeter] = [StreamMeter(settings.players, 'players') for _ in range(num_cams)]
        self._pose_meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in range(num_cams)]
        self._mask_meters: list[StreamMeter] = [StreamMeter(settings.masks, 'masks') for _ in range(num_cams)]
        self.pose_producer = CameraPoseProducer(max_players)
        self.pose_producer.add_pose_set_callback(self._on_pose_set)
        uploader.add_tracklet_callback(self._on_tracklets)
        self.pipelines: list[LowFlowCameraPipeline] = [] if replaying else [
            LowFlowCameraPipeline(i, settings.person_detector, settings.pose_crop, max_players) for i in range(num_cams)]
        for camera_pipeline in self.pipelines:
            camera_pipeline.add_poses_callback(self.pose_producer.submit)
            camera_pipeline.add_masks_callback(self.submit_masks)

    def add_cameras(self, cameras: Sequence[Camera | replay.Camera]) -> None:
        """The cameras: their tracklets with their players to the uploader."""
        for source in cameras:
            source.add_tracklet_callback(self._uploader.submit_tracklets)

    def submit_poses(self, poses: CameraPoses) -> None:
        """A camera's poses that come from elsewhere than its pipeline: a replay's."""
        self.pose_producer.submit(poses)

    def submit_masks(self, masks: CameraMasks) -> None:
        """A camera's masks of one frame, its pipeline's or a replay's, on the thread they come on: to the perception
        frame join."""
        self._mask_meters[masks.cam_id].add(time.perf_counter(), masks.timestamp)
        self._result_callbacks(FrameMasks.of(masks))

    @property
    def streams(self) -> list[list[StreamMeter]]:
        """Its outputs' meters by camera: the players, the poses and the masks."""
        return [self._player_meters, self._pose_meters, self._mask_meters]

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        return (FrameMasks,)

    @property
    def track_ids(self) -> list[int]:
        return self.pose_producer.track_ids

    def add_players_callback(self, callback: TrackletDictCallback[None]) -> None:
        """The players every camera holds, its newest each, on the uploader's thread."""
        self._players_callbacks.add_callback(callback)

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        self.pose_producer.add_frames_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        self.pose_producer.add_pose_set_callback(callback)

    def add_result_callback(self, callback: ResultCallback) -> None:
        """The camera's masks of each frame, on its callback thread, as they came."""
        self._result_callbacks.add_callback(callback)

    def gates(self) -> PlayerGates:
        return PlayerGates(*selector_gates(self.settings.pose_crop))

    def update(self, now: float) -> None:
        update_readout(self._player_meters, now, self.requested_fps)
        update_readout(self._pose_meters, now, self.requested_fps)
        update_readout(self._mask_meters, now, self.requested_fps)

    def start(self) -> None:
        self.pose_producer.start()

    def stop(self) -> None:
        self.pose_producer.stop()

    def wait_ready(self) -> None:
        """Its models run on the camera: none to wait for on the PC."""

    def _on_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """A camera's tracklets in the straight image, on the uploader's thread: the players it holds, with every other
        camera's newest; none of a replay whose recording holds no players."""
        if cam_tracklets.players is None:
            return
        self._player_meters[cam_tracklets.cam_id].add(time.perf_counter(), cam_tracklets.timestamp)
        self._players[cam_tracklets.cam_id] = cam_tracklets.players
        self._players_callbacks({slot: player for players in self._players.values() for slot, player in players.items()})

    def _on_pose_set(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        now: float = time.perf_counter()
        for cam_id, timestamp in timestamps.items():
            self._pose_meters[cam_id].add(now, timestamp)
