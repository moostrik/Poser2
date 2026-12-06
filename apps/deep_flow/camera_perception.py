"""CameraPerception: deep_flow's perception, on the camera, its results taken onto the PC."""

import time
from collections.abc import Callable, Sequence

from modules.camera import CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback
from modules.camera.oak4 import Camera, picker_gates
from modules.recording import replay
from modules.tracker import PlayerGates
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import CameraPoseProducer, Depth, GpuDepth, PerceptionResult, PoseSetCallback, SerialUploader
from modules.utils import Broadcast

from .camera_pipeline import DeepFlowCameraPipeline
from .settings import PerceptionGroup


class CameraPerception:
    """Each camera's pipeline finds the people, tracks them, picks the players and finds their poses; the PC takes them
    as they come, with no tracker of its own: the players from the tracklets the uploader straightened, the poses
    through `CameraPoseProducer`, and each uploaded depth (`Depth`) for the perception frame join. In a replay the
    recording's players and poses come as the camera's. Its readout: each camera's players and pose sets, every
    frame's, against `requested_fps`."""

    def __init__(self, settings: PerceptionGroup, uploader: SerialUploader, cameras: Sequence[Camera | replay.Camera],
                 camera_pipelines: Sequence[DeepFlowCameraPipeline], max_players: int, requested_fps: float) -> None:
        self.settings: PerceptionGroup = settings
        self.requested_fps: float = requested_fps
        self._players: dict[int, TrackletDict[None]] = {}      # each camera's newest, on the uploader's thread
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='camera players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='camera results')
        self._player_meters: list[StreamMeter] = [StreamMeter(settings.players, 'players') for _ in cameras]
        self._pose_meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in cameras]
        self.pose_producer = CameraPoseProducer(max_players)
        self.pose_producer.add_pose_set_callback(self._on_pose_set)
        for source in cameras:                                      # tracklets with its players
            source.add_tracklet_callback(uploader.submit_tracklets)
        uploader.add_tracklet_callback(self._on_tracklets)
        pose_sources: list[DeepFlowCameraPipeline | replay.Camera] = [*camera_pipelines,
                                                                      *(c for c in cameras if isinstance(c, replay.Camera))]
        for pose_source in pose_sources:
            pose_source.add_poses_callback(self.pose_producer.submit)
        uploader.add_finished_gpu_depth_callback(self._on_depth)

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
        return PlayerGates(*picker_gates(self.settings.camera_pose_crop))

    def update(self, now: float) -> None:
        """The readout: each output's rate, latency and verdict at `now`, on the app's tick."""
        _update_readout(self._player_meters, now, self.requested_fps)
        _update_readout(self._pose_meters, now, self.requested_fps)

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


def _update_readout(meters: Sequence[StreamMeter], now: float, requested_fps: float) -> None:
    """The cameras' meters of one output at `now`, against `requested_fps`; the worst camera's, by verdict then rate,
    shown, written last into the group they share."""
    for meter in meters:
        meter.update(now, requested_fps)
    worst: StreamMeter = max(meters, key=lambda meter: (meter.health, -meter.fps))
    if len(meters) > 1:
        worst.update(now, requested_fps)
