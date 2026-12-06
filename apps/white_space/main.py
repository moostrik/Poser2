"""White Space — 3-camera panoramic installation with circular LED light output."""

import math
import time
from pathlib import Path
from functools import partial

import glfw

from modules.camera import CameraFrame, CameraHealth, CameraTracklets, Projection
from modules.camera.oakd import Camera, ModelPipeline, OakColorSensorSettings, WarpSettings
from modules.recording import Player, Recorder, Track, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscReceiver, OscSound
from modules.tracker import PanoramicTracker
from modules.pose import FrameDict, features, pipeline
from modules.perception import pose, crop, BatchUploader, CameraSync, Crop, CropStep, Perception, PoseDetectorModel

from .board import RenderBoard
from .pose import Dummy, dummy_id
from .pose.pipeline import pipeline_spec      # not through the package: it reads the settings, which read the package
from .light import Conductor, Tick
from .inout import OscLightSender, SoundExtras, UdpLightReceiver
from .render import WhiteSpaceRender
from .settings import Settings, Stage, OakGroup
from .statemachine import StateMachine
from .tracker_journal import TrackerJournal

APP_NAME = 'white_space'
DATA_PATH = 'apps/white_space/data'
PROJECTION: Projection = Projection.CYLINDRICAL     # each camera's straight image: the tracker's panorama
TRACKS: list[Track] = [Track.VIDEO, Track.TRACKLETS]     # what the app plays and records

import logging
logger = logging.getLogger(__name__)


class WhiteSpaceMain:
    def __init__(self, simulation: bool = False, interface: bool = True) -> None:
        self.is_running: bool = False
        self.is_finished: bool = False

        # SETTINGS
        self.settings = Settings()
        self.store = SettingsStore(f'{DATA_PATH}/settings')
        self.store.load_default_files(self.settings)
        self.settings.setup.camera.sim_enabled = simulation
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        self.settings.initialize()
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, 'White Space', on_exit=self.stop)

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.num_cams
        logger.info("Settings loaded: %s players, %s cameras, simulation=%s", max_players, num_cams, simulation)
        ps = self.settings.setup.pose
        pose_model: PoseDetectorModel = PoseDetectorModel.RTMPOSE_L
        aspect_ratio: float = pose_model.card.aspect_ratio      # the box the poses' points are in: the pose model's input

        # BLACKBOARD
        self.board = RenderBoard()

        # RECORDING (independent of the show — works stand-alone and during session mode)
        self.sound_extras = SoundExtras(self.settings.setup.inout.osc_sound_sender, max_players)
        self.osc_sound_sender = OscSound(self.settings.setup.inout.osc_sound_sender, max_players, self.sound_extras.slot_count, self.sound_extras)
        # The dummy has its own id above the live players: a source of the LERP stage, polled on the light
        # tick, so it is a pose like any other from there.
        self.dummy = Dummy(self.settings.setup.pose_instrument.dummy, aspect_ratio, ps.angle_calibrator, dummy_id(max_players),
                           Path(DATA_PATH) / "poses.json")
        self.video_recorder = Recorder(self.settings.setup.session.video, num_cams, data_path=DATA_PATH, depth=Track.DEPTH in TRACKS,
                                      chunks=self.settings.setup.session.video.chunks)

        # CAMERA
        self.cameras: list[Camera | replay.Camera] = []
        self.player: Player | None = None
        if self.settings.setup.camera.sim_enabled:
            # The rig is uniform: mono cameras decode their clips straight to gray
            gray = not isinstance(self.settings.setup.camera.cameras[0].sensor, OakColorSensorSettings)
            self.player = Player(self.settings.setup.camera.simulator, num_cams, TRACKS, data_path=DATA_PATH, gray=gray)
            if self.settings.setup.camera.replay:
                # the recordings on the host, without a device
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(replay.Camera(self.player, cam, cam.sensor, cam.imu, cam_id=i, requested_fps=cam.requested_fps))
            else:
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(Camera(cam, i, clips=self.player, device=cam.device, imu=cam.imu, sensor=cam.sensor, ir_lights=cam.ir_lights,
                                               reprojection=cam.reprojection, projection=PROJECTION, fov=self.settings.setup.fov,
                                               warp=cam.warp, model_pipeline=ModelPipeline.PERSONS,
                                               detector=self.settings.setup.camera.camera_person_detector))
        else:
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                self.cameras.append(Camera(cam, i, device=cam.device, imu=cam.imu, sensor=cam.sensor, ir_lights=cam.ir_lights,
                                           reprojection=cam.reprojection, projection=PROJECTION, fov=self.settings.setup.fov, warp=cam.warp,
                                           model_pipeline=ModelPipeline.PERSONS,
                                           detector=self.settings.setup.camera.camera_person_detector))
        self.frame_sync: CameraSync[CameraFrame] = CameraSync(self.settings.setup.camera.frame_sync, 'frame_sync')
        self.uploader = BatchUploader()    # a synced set of the cameras' frames onto the GPU as one batch, on its own thread
        self.tracker = PanoramicTracker(self.settings.setup.tracker, max_players, num_cams)
        self.tracklet_sync: CameraSync[CameraTracklets] = CameraSync(self.settings.setup.camera.tracklet_sync, 'tracklet_sync')
        # PERCEPTION — each uploaded set and the tracker's players, through the crop step to the pose model
        # The crop is cut at the pose model's input size: one antialiased resample from the camera frame
        self.pose_detector = pose.PoseDetector(pose_model, self.settings.setup.pc.pose_detector, self.settings.setup.pc.pose_detector_runner,
                                               max_players)
        self.crops = CropStep(Crop(self.settings.setup.pc.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector), max_players=max_players)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.perception = Perception(max_players, self.crops, self.pose_detector, settings=ps.perception)

        # The camera's thread only hands its frames and tracklets over: the frames to the recorder and the frames'
        # sync, the tracklets to the uploader, which straightens them and hands them to the tracker, the board, the tracklets' sync, the recorder and the
        # journal. The OAK-D finds the players: its YOLOv8n and its tracker (`PERSONS`)
        for camera in self.cameras:
            camera.add_frame_callback(self.frame_sync.submit)          # the live path first, the recorder after it
            camera.add_frame_callback(self.video_recorder.submit_frame)
            camera.add_tracklet_callback(self.uploader.submit_tracklets)
        # What each camera's captures wait for from the first: the tracklets of the device's YOLO, live and through the
        # clip camera (a replay's where the recording plays them, `_expect_played_tracklets`), and the poses of each image
        # set; a recording without tracklets has no players in a replay and plays through the OAK-D (-sim, replay off). The tracklets go through the uploader, which straightens
        # and mirrors them as their frame; the OAK-D's warp on the device delivers them straight already
        replaying: bool = self.settings.setup.camera.sim_enabled and self.settings.setup.camera.replay
        for i in range(num_cams):
            self.video_recorder.expect_tracks(i, tracklets=not replaying, poses=True)
        if self.player is not None and replaying:
            self.player.add_jump_callback(partial(self._expect_played_tracklets, self.player))

        # DETECTION
        features.configure_features(max_players)

        self.tracker.add_tracklet_callback(self.perception.set_tracklets)
        self.tracker.add_tracklet_callback(self.board.set_tracklets)
        # The unfused view, for the calibration display only — two observations of one person on
        # a seam, which the line above reduces to one.
        self.tracker.add_observation_callback(self.board.set_observations)

        # THE SYNCS' HAND-OFFS, each on its own thread: the frames' set to the uploader, the tracklets' to the tracker
        self.frame_sync.add_set_callback(self.uploader.submit_set)
        self.uploader.add_tracklet_callback(self._on_camera_tracklets)    # straightened as the images are
        self.tracklet_sync.add_set_callback(self._on_tracklet_set)

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the board, then the set's snapshot
        # to perception
        self.uploader.add_finished_gpu_image_callback(self.board.set_camera_image)
        self.uploader.add_snapshot_callback(self.perception.submit)
        # DIAGNOSIS — a subscribe-only journal of the tracker's inputs, observations and emitted
        # primaries (JSONL under data/diagnosis), for dissecting identity incidents offline.
        # Always wired; `session.journal.enabled` (panel, settings file or `launcher.py -journal`) toggles
        # capture live, one folder per capture, and the taps return on a flag check while off.
        self.tracker_journal = TrackerJournal(self.settings.setup.session.journal, data_path=DATA_PATH,
                                              meta_provider=self._journal_meta,
                                              track_provider=self.settings.setup.tracker.to_dict)
        self.tracker.add_observation_callback(self.tracker_journal.submit_observations)
        self.tracker.add_tracklet_callback(self.tracker_journal.submit_tracklets)

        self.crops.add_finished_set_callback(self._on_crops)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Perception's poses drive the frame domain;
        # the light tick drives the output domain (LERP, where the dummy joins).
        # Every stage's frames and group record go to the board, which also reads each stage's window; the sound
        # reads LERP, and so do the instrument and the state machine (the group sync on the LERP record).
        self.pipeline = pipeline.PosePipeline(ps.pose_pipeline, pipeline_spec(ps, aspect_ratio, self.settings.setup.light, self.perception, self.dummy, self._column_to_azimuth, self.board.get_playhead_phase,
                                                   self.board.get_playhead_bars))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_group_callback(stage, partial(self.board.set_group, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_frames_callback(Stage.LERP, partial(self.osc_sound_sender.submit_frames, int(Stage.LERP)))
        self.perception.add_pose_set_callback(self._record_poses)     # each image set's poses, with the video
        # WS PIPELINE — light output
        # The show reads LERP poses: the stable eye azimuth, and the only stage with PlayheadOffset.
        self.conductor = Conductor(self.settings.setup.light, max_players, num_cams, self.settings.setup.pose_instrument, board=self.board,
                                   pose_stage=int(Stage.LERP))
        # One receiver per domain, matching each source's actual transport: the fixture
        # firmware sends the fall as a plain UDP text packet (not OSC) to the light
        # receiver's port; Max sends /WS/idle/blue/left and /right as real OSC (the UDP
        # receiver could never decode their float args). Don't cross-bind them.
        self.osc_light_sender   = OscLightSender(self.settings.setup.inout.osc_light_sender, self.settings.setup.light.motor)
        self.udp_light_receiver = UdpLightReceiver(self.settings.setup.inout.udp_light_receiver)
        self.osc_sound_receiver = OscReceiver(self.settings.setup.inout.osc_sound_receiver)
        self.udp_light_receiver.bind("/WS/sensor/fall", self.conductor.set_fall)
        # Sound levels from Max (one 0..1 float each) → board → the beam_blue_sound layer.
        self.osc_sound_receiver.bind("/WS/idle/blue/left",  self._on_sound_level_left)
        self.osc_sound_receiver.bind("/WS/idle/blue/right", self._on_sound_level_right)
        self.conductor.add_light_frame_callback(self.osc_light_sender.submit_light_frame)
        self.conductor.add_light_frame_callback(self.sound_extras.set_light_frame)

        # STATE MACHINE — the show's single decision maker; commands the Conductor through
        # its three channels (look, layer resets, motor) and emits state to board + OSC.
        self.state_machine = StateMachine(
            self.settings.setup.states, self.settings.setup.light, board=self.board,
            set_mix=self.conductor.set_mix,
            reset_layers=self.conductor.reset_layers,
            set_motor=self.conductor.set_motor_mode,
            pose_stage=int(Stage.LERP),
        )
        self.state_machine.add_state_callback(self.osc_sound_sender.set_sequencer_state)

        # CAMERA HEALTH — the worst camera's verdict, as one pinned light. A setup aid; nothing downstream reads it.
        self.camera_health = CameraHealth(self.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = WhiteSpaceRender(self.board, self.settings.setup.render, self.settings.setup.render.window, self.settings.setup.tracker,
                                       self.cameras, aspect_ratio, max_players, num_cams)
        for camera in self.cameras:
            self.render.add_update_callback(camera.update)
        self.render.add_update_callback(self.camera_health.update)
        # In order: LERP first, which stamps this tick's hit on the poses and writes the streak and the group
        # sync to the board; then the state machine reads them; then the layers draw on the same.
        self.conductor.add_update_callback(self._update_poses)
        self.conductor.add_update_callback(self.state_machine.update)
        self.render.add_exit_callback(self.stop)
        self.render.input.add_key_callback(self._on_key)

    def start(self) -> None:
        self.panel_server.start()

        # The models before perception, perception before the uploader: each stage's inputs come once it runs
        self.pose_detector.start()
        self.pipeline.start()
        self.perception.start()
        self.tracker.start()
        self.uploader.start()
        self.frame_sync.start()
        self.tracklet_sync.start()
        for camera in self.cameras:
            camera.start()
        self.settings.setup.camera.bind(OakGroup.straighten, self._on_straighten)
        self.conductor.start()
        self.osc_light_sender.start()
        self.osc_sound_receiver.start()
        self.udp_light_receiver.start()

        self.osc_sound_sender.start()

        if self.player:
            self.player.start()
        self.video_recorder.start()
        self.tracker_journal.start()

        self.is_running = True

    def _on_sound_level_left(self, level: float = 0.0, *_rest: object) -> None:
        """OSC callback for /WS/idle/blue/left — store the Max soundscape's left level."""
        self.board.set_sound_level_left(float(level))

    def _on_sound_level_right(self, level: float = 0.0, *_rest: object) -> None:
        """OSC callback for /WS/idle/blue/right — store the Max soundscape's right level."""
        self.board.set_sound_level_right(float(level))

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets (a replay's recorded ones in -sim), straightened as the images are, on the uploader's
        thread, to the tracker, the board, the tracklets' sync, the recorder and the journal."""
        self.tracker.submit_cam_tracklets(cam_tracklets)
        self.board.set_camera_tracklets(cam_tracklets)
        self.tracklet_sync.submit(cam_tracklets)
        self.video_recorder.submit_tracklets(cam_tracklets)
        self.tracker_journal.submit_cam_tracklets(cam_tracklets)

    def _on_tracklet_set(self, items: dict[int, CameraTracklets]) -> None:
        """A set of the cameras' tracklet messages, on the tracklets' sync's thread: the tracker's update, at the newest
        of their capture times."""
        self.tracker.update(max(message.timestamp for message in items.values()))

    def _on_crops(self, poses: FrameDict | None, crops: crop.CropImageDict, timestamps: dict[int, float]) -> None:
        """The pose crops, written, on perception's thread, to the board, which keeps the latest: a player whose crop is
        None (its image dropped) keeps its last one, and all keep theirs off the pose model's turn."""
        if poses is None:
            return
        last = self.board.get_crop_image
        self.board.set_crop_images({track_id: image if image.crop is not None else last(track_id) or image
                                    for track_id, image in crops.items()})

    def _record_poses(self, poses: FrameDict | None, timestamps: dict[int, float]) -> None:
        """An image set's poses with its capture times, on the producer's thread, to the recorder as they are: their
        hand-over, stamped here; the recorder packs them on its own thread. A set not run has none."""
        if poses is None:
            return
        self.video_recorder.submit_poses(poses, timestamps, time.perf_counter())

    def _expect_played_tracklets(self, player: Player) -> None:
        """A recording starts to play, on the player's thread: the recorder hears whether tracklets come, which they do
        where the camera's frames play them."""
        for camera in self.cameras:
            self.video_recorder.expect_tracks(camera.cam_id, tracklets=player.plays(camera.cam_id, Track.TRACKLETS), poses=True)

    def _column_to_azimuth(self, cam_id: int, x: float) -> float:
        """A camera column's world azimuth in radians, through the tracker's own geometry."""
        return math.radians(self.tracker.column_to_azimuth(cam_id, x))

    def _on_key(self, _window: int, key: int, action: int, _mods: int) -> None:
        """Render-window hotkeys: M marks an incident in the tracker journal."""
        if key == glfw.KEY_M and action == glfw.PRESS:
            self.tracker_journal.mark()

    def _journal_meta(self) -> dict:
        """The journal's meta line: the numbers an offline analysis recomputes the gates from."""
        sim = self.settings.setup.camera.simulator
        return {
            'app': APP_NAME,
            'num_cams': self.settings.setup.num_cams,
            'max_players': self.settings.setup.max_players,
            'fps': self.settings.setup.input_fps,
            'track': self.settings.setup.tracker.to_dict(),
            'source': {'folder': sim.folder, 'start': sim.in_out[0], 'end': sim.in_out[1]}
                      if self.player else None,
        }

    def _update_poses(self, tick: Tick) -> None:
        """The light tick drives the pipeline's output domain (LERP) at the time the tick was paced for, so the
        LERP frames carry a regular stamp whatever the tick's lateness."""
        self.pipeline.update(pipeline.Domain.OUTPUT, tick.deadline)

    def _on_straighten(self, value=None) -> None:
        """The camera group's Straighten: each camera's pressed in turn."""
        for camera in self.settings.setup.camera.cameras:
            WarpSettings.straighten.fire(camera.warp)

    def stop(self) -> None:
        if not self.is_running:
            return
        self.is_running = False

        self.panel_server.stop()

        self.render.stop()

        if self.player:
            self.player.stop()
        self.settings.setup.camera.unbind(OakGroup.straighten, self._on_straighten)
        for camera in self.cameras:
            camera.stop()
        self.frame_sync.stop()
        self.tracklet_sync.stop()
        self.uploader.stop()
        self.perception.stop()
        self.pipeline.stop()
        self.video_recorder.stop()

        self.tracker.stop()
        self.tracker_journal.stop()
        self.osc_sound_sender.stop()
        self.state_machine.stop()
        self.osc_light_sender.stop()
        self.osc_sound_receiver.stop()
        self.udp_light_receiver.stop()
        self.conductor.stop()

        self.pose_detector.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True
