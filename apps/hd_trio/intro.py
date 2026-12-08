"""Intro: the intro figure, one camera's player in a session recording, played in the intro states (HD_TRIO.md, The
intro figure)."""

import logging
from functools import partial
from threading import Event, Lock

from modules.board import FrameStoreMixin
from modules.camera import CameraPoses, CameraTrackCodec
from modules.perception import CameraPoseProducer, PoseTrackCodec
from modules.pose import nodes, pipeline, FrameDict
from modules.recording import Player, TrackReplay
from modules.sequencer import SequencerState

from .pose.pipeline import pipeline_spec
from .settings import IntroSettings, PoseGroup, HdTrioState, Stage

logger = logging.getLogger(__name__)

INTRO_STATES: tuple[HdTrioState, ...] = (HdTrioState.WHITE_POSE, HdTrioState.FLUID, HdTrioState.PRACTICE, HdTrioState.ENJOY_IN)


class IntroFrames(FrameStoreMixin):
    """The intro figure's frames by stage, which its window reads (`HasFrames`)."""


class Intro:
    """Plays `cam_id`'s poses of the intro recording through a second instance of the app's pose stages, into its
    `frames`. The sequencer's state drives it: it plays from the in marker when an intro state comes, stops when they
    go, and stops at the out marker, so the figure plays once."""

    def __init__(self, settings: IntroSettings, pose: PoseGroup, num_cams: int, max_players: int, aspect_ratio: float,
                 data_path: str) -> None:
        """`pose` is the app's pose settings, whose stages it builds again; `aspect_ratio` the pose model's input's."""
        self.settings: IntroSettings = settings
        self.frames: IntroFrames = IntroFrames()

        pose_codec = PoseTrackCodec()
        self._player: Player = Player(settings.player, num_cams, [*CameraTrackCodec(depth=False).headers, *pose_codec.headers],
                                      data_path=data_path)
        self._replay: TrackReplay = TrackReplay(self._player, pose_codec, settings.cam_id, 'Intro')
        self._producer: CameraPoseProducer = CameraPoseProducer(max_players)
        self._pipeline_settings: pipeline.PosePipelineSettings = pipeline.PosePipelineSettings()
        self._pipeline: pipeline.PosePipeline = pipeline.PosePipeline(
            self._pipeline_settings, pipeline_spec(pose, self._producer, aspect_ratio, nodes.SimilarityResultHold()))

        self._replay.add_callback(self._on_poses)
        for stage in Stage:
            self._pipeline.add_frames_callback(stage, partial(self._store, stage))
        self._player.add_loop_callback(self._on_loop)

        self._playing: Event = Event()          # set and cleared on the render's tick, read on the stages' threads
        self._ended: Event = Event()            # the out marker reached, on the player's thread
        self._lock: Lock = Lock()
        self._loops: int = 0                    # the player's starts at the in marker since it was asked to play
        self._in_intro: bool | None = None      # whether the last state was an intro state; None before the first

    def start(self) -> None:
        self._replay.start()
        self._producer.start()
        self._pipeline.start()
        self._player.start()

    def stop(self) -> None:
        self._player.stop()
        self._replay.stop()
        self._replay.join(timeout=10)
        self._producer.stop()
        self._pipeline.stop()

    def set_sequencer_state(self, snapshot: SequencerState) -> None:
        """The sequencer's state, each tick: entering the intro states plays the figure, leaving them stops it."""
        in_intro: bool = HdTrioState(snapshot.state) in INTRO_STATES
        if in_intro == self._in_intro:
            return
        self._in_intro = in_intro
        if in_intro:
            self._play()
        else:
            self._stop()

    def update(self, now: float) -> None:
        """The render's tick at `now`: the out marker's stop, the LERP stage while it plays, no frames while not."""
        if self._ended.is_set():
            self._stop()
        if self._playing.is_set():
            self._pipeline.update(pipeline.Domain.OUTPUT, now)
        else:
            for stage in Stage:
                self.frames.set_frames(stage, {})

    def _play(self) -> None:
        folder: str = self.settings.player.folder
        if not folder:
            return
        with self._lock:
            self._loops = 0
        self._ended.clear()
        self._pipeline.reset()
        self._playing.set()
        self._player.play(True, folder)

    def _stop(self) -> None:
        self._ended.clear()
        self._playing.clear()
        self._player.play(False)

    def _on_loop(self) -> None:
        """The player at the in marker, on its thread: its first start is the play, its next the out marker."""
        with self._lock:
            self._loops += 1
            if self._loops > 1:
                self._ended.set()

    def _on_poses(self, poses: CameraPoses) -> None:
        if self._playing.is_set():
            self._producer.submit(poses)

    def _store(self, stage: Stage, frames: FrameDict) -> None:
        if self._playing.is_set():
            self.frames.set_frames(stage, frames)
