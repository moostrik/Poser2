"""CameraPerception: deep_flow's perception, on the camera, its results taken onto the PC."""

import time
from collections.abc import Callable, Sequence

import depthai as dai

from modules.camera import CameraPoses, CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback, update_readout, replay
from modules.camera.oak4 import Camera, input_size, selector_gates
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import CameraPoseProducer, Depth, GpuDepth, PerceptionResult, PlayerGates, PoseSetCallback, SerialUploader
from modules.utils import Broadcast

from .camera_pipeline import DeepFlowCameraPipeline
from .settings import PerceptionGroup


class CameraPerception:
    """Each camera's pipeline finds the people, tracks them, picks the players and finds their poses; the PC takes them
    as they come, with no tracker of its own: the players from the tracklets the uploader straightened, the poses
    through `CameraPoseProducer`, and each uploaded depth (`Depth`) for the perception frame join. It makes each
    camera's pipeline (`pipelines`), which the camera takes at its construction, and takes the cameras after
    (`add_cameras`). In a replay it makes no pipelines: the recording's players come as the camera's, its poses as the app
    hands them (`submit_poses`). Its
    readout: each camera's players and pose sets, every frame's, against `requested_fps`."""

    def __init__(self, settings: PerceptionGroup, uploader: SerialUploader, num_cams: int, max_players: int,
                 replaying: bool, requested_fps: float) -> None:
        self.settings: PerceptionGroup = settings
        self.requested_fps: float = requested_fps
        self._uploader: SerialUploader = uploader
        width, height = input_size(dai.NNArchive(DeepFlowCameraPipeline.pose_archive))
        self.aspect_ratio: float = width / height       # the pose archive's input: the box of the poses' points, a replay's too
        self._players: dict[int, TrackletDict[None]] = {}      # each camera's newest, on the uploader's thread
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='camera players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='camera results')
        self._player_meters: list[StreamMeter] = [StreamMeter(settings.players, 'players') for _ in range(num_cams)]
        self._pose_meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in range(num_cams)]
        self.pose_producer = CameraPoseProducer(max_players)
        self.pose_producer.add_pose_set_callback(self._on_pose_set)
        uploader.add_tracklet_callback(self._on_tracklets)
        self.pipelines: list[DeepFlowCameraPipeline] = [] if replaying else [
            DeepFlowCameraPipeline(i, settings.camera_person_detector, settings.camera_pose_crop, max_players)
            for i in range(num_cams)]
        for camera_pipeline in self.pipelines:
            camera_pipeline.add_poses_callback(self.pose_producer.submit)
        uploader.add_finished_gpu_depth_callback(self._on_depth)

    def add_cameras(self, cameras: Sequence[Camera | replay.Camera]) -> None:
        """The cameras: their tracklets with their players to the uploader."""
        for source in cameras:
            source.add_tracklet_callback(self._uploader.submit_tracklets)

    def submit_poses(self, poses: CameraPoses) -> None:
        """A camera's poses that come from elsewhere than its pipeline: a replay's."""
        self.pose_producer.submit(poses)

    @property
    def streams(self) -> list[list[StreamMeter]]:
        """Its outputs' meters by camera: the players and the poses."""
        return [self._player_meters, self._pose_meters]

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        return (Depth,)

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

    def add_result_callback(self, callback: Callable[[PerceptionResult], None]) -> None:
        """Each uploaded depth, on the uploader's thread."""
        self._result_callbacks.add_callback(callback)

    def gates(self) -> PlayerGates:
        """The gates the camera picks its players by, as the perception monitor draws them."""
        return PlayerGates(*selector_gates(self.settings.camera_pose_crop))

    def update(self, now: float) -> None:
        """The readout: each output's rate, latency and verdict at `now`, on the app's tick."""
        update_readout(self._player_meters, now, self.requested_fps)
        update_readout(self._pose_meters, now, self.requested_fps)

    def start(self) -> None:
        self.pose_producer.start()

    def stop(self) -> None:
        self.pose_producer.stop()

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

    def _on_depth(self, depth: GpuDepth) -> None:
        self._result_callbacks(Depth.of(depth))
