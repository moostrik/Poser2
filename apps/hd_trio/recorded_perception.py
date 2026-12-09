"""RecordedPerception: hd_trio's perception from a recording, its tracklets, poses and masks played in its place."""

from collections.abc import Sequence

from modules.camera import CameraSource, CameraTrackletCallback, StreamMeter, TrackletDictCallback
from modules.recording import Player, TrackReplay
from modules.pose import FrameDictCallback
from modules.perception import CameraPoseProducer, Masks, PerceptionResult, PoseSetCallback, PoseTrackCodec, segmentation
from modules.utils import Broadcast

from .perception_route import MasksCallback, ResultCallback


class RecordedPerception:
    """Each camera's recorded tracklets, poses and masks, played by `player`, take the perception's place: the poses
    through a `CameraPoseProducer`, the tracklets from the cameras, which replay them. No model runs, and no player is
    picked: the recorded tracklets are named with theirs."""

    def __init__(self, player: Player, pose_codec: PoseTrackCodec, masks_codec: segmentation.SegmentationMasksTrackCodec,
                 cameras: Sequence[CameraSource], max_players: int) -> None:
        self._result_callbacks: Broadcast[[PerceptionResult]] = Broadcast(name='recorded results')
        self._masks_callbacks: Broadcast[[Masks]] = Broadcast(name='recorded masks')
        self._cameras: Sequence[CameraSource] = cameras

        self.pose_producer = CameraPoseProducer(max_players)
        self._track_replays: list[TrackReplay] = []
        for i in range(len(cameras)):
            pose_replay = TrackReplay(player, pose_codec, i, 'Poses')
            pose_replay.add_callback(self.pose_producer.submit)
            masks_replay = TrackReplay(player, masks_codec, i, 'Masks')
            masks_replay.add_callback(self._on_masks)
            self._track_replays += [pose_replay, masks_replay]

    @property
    def streams(self) -> list[list[StreamMeter]]:
        return []

    @property
    def join_results(self) -> tuple[type[PerceptionResult], ...]:
        return (Masks,)

    @property
    def track_ids(self) -> list[int]:
        return self.pose_producer.track_ids

    def add_players_callback(self, callback: TrackletDictCallback[None]) -> None:
        """None: the recording's players are in its tracklets."""

    def add_camera_tracklets_callback(self, callback: CameraTrackletCallback) -> None:
        """Each camera's recorded tracklets, on its thread."""
        for camera in self._cameras:
            camera.add_tracklet_callback(callback)

    def add_cam_tracklets_callback(self, callback: CameraTrackletCallback) -> None:
        """Each camera's recorded tracklets, on its thread: they are named with their players."""
        for camera in self._cameras:
            camera.add_tracklet_callback(callback)

    def add_frames_callback(self, callback: FrameDictCallback) -> None:
        self.pose_producer.add_frames_callback(callback)

    def add_pose_set_callback(self, callback: PoseSetCallback) -> None:
        self.pose_producer.add_pose_set_callback(callback)

    def add_result_callback(self, callback: ResultCallback) -> None:
        """The recorded masks, on their replay's thread."""
        self._result_callbacks.add_callback(callback)

    def add_masks_callback(self, callback: MasksCallback) -> None:
        """The recorded masks, on their replay's thread, as the segmentation's."""
        self._masks_callbacks.add_callback(callback)

    def update(self, now: float) -> None:
        """No readout: no model runs."""

    def start(self) -> None:
        self.pose_producer.start()
        for track_replay in self._track_replays:
            track_replay.start()

    def wait_ready(self) -> None:
        """No model to wait for."""

    def stop(self) -> None:
        for track_replay in self._track_replays:
            track_replay.stop()
        self.pose_producer.stop()
        for track_replay in self._track_replays:
            track_replay.join(timeout=10)

    def _on_masks(self, masks: Masks) -> None:
        """A camera's recorded masks, to the perception frame join and the recorder, as the segmentation's."""
        self._result_callbacks(masks)
        self._masks_callbacks(masks)
