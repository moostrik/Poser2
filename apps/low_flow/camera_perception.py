"""CameraPerception: low_flow's perception on the camera (`device` CAMERA), its results taken onto the PC."""

import time
from collections.abc import Sequence

from modules.camera import CameraMasks, CameraTracklets, StreamMeter, TrackletDict, TrackletDictCallback
from modules.camera.oak4 import Camera, picker_gates
from modules.recording import replay
from modules.tracker import PlayerGates
from modules.pose import FrameDict, FrameDictCallback
from modules.perception import CameraPoseProducer, FrameMasks, PerceptionResult, PoseSetCallback, SerialUploader
from modules.utils import Broadcast

from .camera_pipeline import LowFlowCameraPipeline
from .perception_readout import update_readout
from .perception_route import AskedCallback, ResultCallback
from .settings import PerceptionGroup


class CameraPerception:
    """Each camera's pipeline finds the people, tracks them, picks the players and finds their poses and masks; the PC
    takes them as they come, with no tracker of its own: the players from the tracklets the uploader straightened, the
    poses through `CameraPoseProducer`, the masks (`FrameMasks`) for the perception frame join. In a replay the
    recording's players and poses come as the camera's, and the recording holds no masks. Its readout: each camera's
    players, pose sets and masks, every frame's, against `requested_fps`; no masks in a replay."""

    def __init__(self, settings: PerceptionGroup, uploader: SerialUploader, cameras: Sequence[Camera | replay.Camera],
                 camera_pipelines: Sequence[LowFlowCameraPipeline], max_players: int, replaying: bool,
                 requested_fps: float) -> None:
        self.settings: PerceptionGroup = settings
        self.requested_fps: float = requested_fps
        for group in (settings.person_detector_runner, settings.pose_detector_runner, settings.person_segmenter,
                      settings.person_segmenter_runner):
            group.set_inactive()
        self._replaying: bool = replaying
        self._players: dict[int, TrackletDict[None]] = {}      # each camera's newest of its own, on the uploader's thread
        self._players_callbacks: Broadcast[[TrackletDict[None]]] = Broadcast(name='camera players')
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='camera results')
        self._player_meters: list[StreamMeter] = [StreamMeter(settings.players, 'players') for _ in cameras]
        self._pose_meters: list[StreamMeter] = [StreamMeter(settings.poses, 'poses') for _ in cameras]
        self._mask_meters: list[StreamMeter] = [] if replaying else [StreamMeter(settings.masks, 'masks') for _ in cameras]
        self.pose_producer = CameraPoseProducer(max_players)
        self.pose_producer.add_pose_set_callback(self._on_pose_set)
        for source in cameras:                                      # tracklets with its players
            source.add_tracklet_callback(uploader.submit_tracklets)
        uploader.add_tracklet_callback(self._on_tracklets)
        pose_sources: list[LowFlowCameraPipeline | replay.Camera] = [*camera_pipelines,
                                                                     *(c for c in cameras if isinstance(c, replay.Camera))]
        for pose_source in pose_sources:
            pose_source.add_poses_callback(self.pose_producer.submit)
        for camera_pipeline in camera_pipelines:
            camera_pipeline.add_masks_callback(self._on_masks)

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        return () if self._replaying else (FrameMasks,)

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

    def add_asked_callback(self, callback: AskedCallback) -> None:
        """None: the camera's masks come for every frame."""

    def gates(self) -> PlayerGates:
        return PlayerGates(*picker_gates(self.settings.camera_pose_crop))

    def update(self, now: float) -> None:
        update_readout(self._player_meters, now, self.requested_fps)
        update_readout(self._pose_meters, now, self.requested_fps)
        update_readout(self._mask_meters, now, self.requested_fps)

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

    def _on_pose_set(self, poses: FrameDict, timestamps: dict[int, float]) -> None:
        now: float = time.perf_counter()
        for cam_id, timestamp in timestamps.items():
            self._pose_meters[cam_id].add(now, timestamp)

    def _on_masks(self, masks: CameraMasks) -> None:
        self._mask_meters[masks.cam_id].add(time.perf_counter(), masks.timestamp)
        self._result_callbacks(FrameMasks.of(masks))
