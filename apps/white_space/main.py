"""White Space — 3-camera panoramic installation with circular LED light output."""

import math
import time
from pathlib import Path
from functools import partial

import glfw

from modules.camera import CameraFrame, CameraHealth, CameraSource, CameraTracklets, ModelChain
from modules.camera.oakd import Camera, WarpSettings
from modules.recording import ChunkTimer, Player, Recorder as VideoRecorder, replay
from modules.settings import SettingsStore
from modules.panel import PanelServer
from modules.inout import OscReceiver, OscSound
from modules.tracker import PanoramicTracker, SortTracker
from modules.pose import FrameDict, features, has_points
from modules.pose.pipeline import Domain, PosePipeline
from modules.inference import pose, person, crop, BatchUploader, CameraSync, CropExtractor, Inference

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

import logging
logger = logging.getLogger(__name__)


class WhiteSpaceMain:
    def __init__(self, simulation: bool = False, interface: bool = True) -> None:
        self.is_running: bool = False
        self.is_finished: bool = False

        # SETTINGS
        self.settings = Settings()
        self.store = SettingsStore(f'{DATA_PATH}/settings')
        self.store.load_startup(self.settings)
        self.settings.setup.camera.sim_enabled = simulation
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        # The crop is the pose model's input, so it is cut at that size: one antialiased resample
        # from the camera frame, rather than a larger crop the runner scales down again. Derived
        # from the model so a change of pose resolution cannot silently reintroduce the second one.
        crop_settings = self.settings.setup.pose.pose_crop
        crop_settings.output_width = self.settings.setup.pose.pose.width
        crop_settings.output_height = self.settings.setup.pose.pose.height
        self.settings.initialize()
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, on_exit=self.stop)

        max_players: int = self.settings.setup.max_players
        num_cams: int = self.settings.setup.camera.num_cams
        logger.info("Settings loaded: %s players, %s cameras, simulation=%s", max_players, num_cams, simulation)
        ps = self.settings.setup.pose

        # BLACKBOARD
        self.board = RenderBoard()

        # RECORDING (independent of the show — works stand-alone and during session mode)
        self.chunk_timer = ChunkTimer(self.settings.setup.session.control)
        self.sound_extras = SoundExtras(self.settings.setup.inout.osc_sound_sender)
        self.osc_sound_sender = OscSound(self.settings.setup.inout.osc_sound_sender, self.sound_extras.slot_count, self.sound_extras)
        # The dummy has its own id above the live players: a source of the LERP stage, polled on the light
        # tick, so it is a pose like any other from there.
        self.dummy = Dummy(self.settings.setup.pose_instrument.dummy, ps.angle_extractor, ps.angle_calibrator, dummy_id(max_players),
                           Path(DATA_PATH) / "poses.json")
        self.video_recorder = VideoRecorder(self.settings.setup.session.video, straightened=True, data_path=DATA_PATH)  # the OAK-D's warp straightens

        # CAMERA
        self.cameras: list[CameraSource] = []
        self.player: Player | None = None
        self.person_detector: person.PersonDetector | None = None      # the PC detector, live and in playback: the last model of inference
        self.sort_trackers: list[SortTracker] = []                     # its boxes into each camera's tracklets
        if self.settings.setup.camera.person_detector.enabled:
            self.person_detector = person.PersonDetector(self.settings.setup.camera.person_detector)
            self.sort_trackers = [SortTracker(i) for i in range(num_cams)]
            for sort_tracker in self.sort_trackers:
                self.person_detector.add_detection_callback(sort_tracker.submit_detection)
        if self.settings.setup.camera.sim_enabled:
            # The rig is uniform: mono cameras decode their clips straight to gray
            gray = not self.settings.setup.camera.cameras[0].color
            self.player = Player(self.settings.setup.camera.simulator, data_path=DATA_PATH, gray=gray)
            if self.settings.setup.camera.replay:
                # the recordings on the host, without a device
                for i in range(num_cams):
                    self.cameras.append(replay.Camera(self.player, self.settings.setup.camera.cameras[i].readings, i))
            else:
                for i in range(num_cams):
                    cam = self.settings.setup.camera.cameras[i]
                    self.cameras.append(Camera(cam, i, clips=self.player, warp=cam.warp))
        else:
            for i in range(num_cams):
                cam = self.settings.setup.camera.cameras[i]
                self.cameras.append(Camera(cam, i, warp=cam.warp))
        self.frame_sync: CameraSync[CameraFrame] = CameraSync(self.settings.setup.camera.frame_sync, 'frame_sync')
        self.uploader = BatchUploader()          # a synced set of the cameras' frames onto the GPU as one batch, on its own thread
        self.tracker = PanoramicTracker(self.settings.setup.tracker, max_players, num_cams)
        self.tracklet_sync: CameraSync[CameraTracklets] = CameraSync(self.settings.setup.camera.tracklet_sync, 'tracklet_sync')
        # INFERENCE — each uploaded set and the tracker's players, through the crop step to the pose model
        self.crops = CropExtractor(ps.pose_crop)
        self.pose_estimator = pose.PoseEstimator(ps.pose)
        self.crops.add_image_callback(self.pose_estimator.submit)
        self.inference = Inference(ps.inference, max_players, self.crops, self.pose_estimator, self.person_detector)

        # The camera's thread only hands its frames and tracklets over: the frames to the recorder and the frames'
        # sync, the tracklets to the uploader, which straightens them and hands them to the tracker, the board, the tracklets' sync, the recorder and the
        # journal. The tracklets are the camera's, or with the PC detector on the SORT trackers': the tracker gets one source
        for camera in self.cameras:
            camera.add_frame_callback(self.frame_sync.submit)          # the live path first, the recorder after it
            camera.add_frame_callback(self.video_recorder.submit_frame)
            camera.add_tracklet_callback(self.uploader.submit_tracklets)
        for sort_tracker in self.sort_trackers:
            sort_tracker.add_tracklet_callback(self._on_detected_tracklets)
        # What each camera's captures wait for from the first: tracklets with the PC detector on, or with the
        # device's YOLO on, live and through the clip camera (a replay's come or not with the recording); the crop
        # step says per set whether it asked poses (`_on_asked`). The tracklets go through the uploader, which straightens
        # and mirrors them as their frame; the OAK-D's warp on the device delivers them straight already
        camera_detecting: bool = self.settings.setup.camera.model_chain != ModelChain.OFF and not (self.settings.setup.camera.sim_enabled and self.settings.setup.camera.replay)
        for i in range(num_cams):
            self.video_recorder.expect_tracks(i, tracklets=camera_detecting or self._host_detecting(), poses=True)

        # DETECTION
        features.configure_features(max_players)

        self.tracker.add_tracklet_callback(self.inference.set_tracklets)
        self.tracker.add_tracklet_callback(self.board.set_tracklets)
        # The unfused view, for the calibration display only — two observations of one person on
        # a seam, which the line above reduces to one.
        self.tracker.add_observation_callback(self.board.set_observations)
        # The crop step, on inference's thread, tells the poses asked per camera
        self.crops.add_asked_callback(self._on_asked)

        # THE SYNCS' HAND-OFFS, each on its own thread: the frames' set to the uploader, the tracklets' to the tracker
        self.frame_sync.add_set_callback(self.uploader.submit_set)
        self.uploader.add_tracklet_callback(self._on_camera_tracklets)    # straightened as the images are
        self.tracklet_sync.add_set_callback(self._on_tracklet_set)

        # THE UPLOADER'S HAND-OFFS, in order on its thread: each uploaded image to the board, then the set's snapshot
        # to inference
        self.uploader.add_finished_gpu_image_callback(self.board.set_camera_image)
        self.uploader.add_snapshot_callback(self.inference.submit)
        # DIAGNOSIS — a subscribe-only journal of the tracker's inputs, observations and emitted
        # primaries (JSONL under data/diagnosis), for dissecting identity incidents offline.
        # Always wired; `session.journal.enabled` (panel, settings file or `launcher.py -journal`) toggles
        # capture live, one folder per capture, and the taps return on a flag check while off.
        self.tracker_journal = TrackerJournal(self.settings.setup.session.journal, data_path=DATA_PATH,
                                              meta_provider=self._journal_meta,
                                              track_provider=self.settings.setup.tracker.to_dict)
        self.tracker.add_observation_callback(self.tracker_journal.submit_observations)
        self.tracker.add_tracklet_callback(self.tracker_journal.submit_tracklets)

        self.crops.add_finished_image_callback(self._on_crops)

        # POSE PIPELINE — the stages are declared in pose/pipeline.py. Inference's poses drive the frame domain;
        # the light tick drives the output domain (LERP, where the dummy joins).
        # Every stage's frames and group record go to the board, which also reads each stage's window; the sound
        # reads LERP, and so do the instrument and the state machine (the group sync on the LERP record).
        self.pipeline = PosePipeline(pipeline_spec(ps, self.settings.setup.light, self.inference, self.dummy, self._column_to_azimuth, self.board.get_playhead_phase,
                                                   self.board.get_playhead_bars))
        for stage in Stage:
            self.pipeline.add_frames_callback(stage, partial(self.board.set_frames, stage))
            self.pipeline.add_group_callback(stage, partial(self.board.set_group, stage))
            self.board.set_window_source(stage, self.pipeline.window(stage))
        self.pipeline.add_frames_callback(Stage.LERP, partial(self.osc_sound_sender.submit_frames, int(Stage.LERP)))
        self.pipeline.add_frames_callback(Stage.RAW, self._record_poses)     # the RAW stage's poses, with the video
        # WS PIPELINE — light output
        # The show reads LERP poses: the stable eye azimuth, and the only stage with PlayheadOffset.
        self.conductor = Conductor(self.settings.setup.light, self.settings.setup.pose_instrument, board=self.board, pose_stage=int(Stage.LERP))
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

        # CAMERA HEALTH — compares each camera's own IMU reading with its correction and its frame rate with the
        # settings file, and summarises them as pinned indicators. A setup aid; nothing downstream reads it.
        self.camera_health = CameraHealth(self.settings.setup.camera.cameras, self.settings.setup.camera.camera_health)

        # RENDER
        self.render = WhiteSpaceRender(self.board, self.settings.setup.render, self.settings.setup.windows, self.settings.setup.tracker,
                                       self.settings.setup.camera.cameras, ps.angle_extractor)
        self.render.add_update_callback(self.camera_health.update)
        self.render.add_update_callback(self._update_drops)
        # In order: LERP first, which stamps this tick's hit on the poses and writes the streak and the group
        # sync to the board; then the state machine reads them; then the layers draw on the same.
        self.conductor.add_update_callback(self._update_poses)
        self.conductor.add_update_callback(self.state_machine.update)
        self.render.add_exit_callback(self.stop)
        self.render.input.add_key_callback(self._on_key)

    def start(self) -> None:
        self.panel_server.start()

        # The models before inference, inference before the uploader: each stage's inputs come once it runs
        if self.person_detector is not None:
            self.person_detector.start()
        self.pose_estimator.start()
        self.pipeline.start()
        self.inference.start()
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

    def _host_detecting(self) -> bool:
        return self.person_detector is not None

    def _on_camera_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The camera's tracklets (a replay's recorded ones in -sim), straightened as the images are, on the uploader's
        thread, unless the PC detector is on."""
        if not self._host_detecting():
            self._hand_over_tracklets(cam_tracklets)

    def _on_detected_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The SORT trackers' tracklets, on the detector's thread, while the PC detector is on."""
        if self._host_detecting():
            self._hand_over_tracklets(cam_tracklets)

    def _hand_over_tracklets(self, cam_tracklets: CameraTracklets) -> None:
        """The tracklets to the tracker, the board, the tracklets' sync, the recorder and the journal."""
        self.tracker.submit_cam_tracklets(cam_tracklets)
        self.board.set_camera_tracklets(cam_tracklets)
        self.tracklet_sync.submit(cam_tracklets)
        self.video_recorder.submit_tracklets(cam_tracklets)
        self.tracker_journal.submit_cam_tracklets(cam_tracklets)

    def _on_tracklet_set(self, items: dict[int, CameraTracklets]) -> None:
        """A set of the cameras' tracklet messages, on the tracklets' sync's thread: the tracker's update, at the newest
        of their capture times."""
        self.tracker.update(max(message.timestamp for message in items.values()))

    def _on_asked(self, timestamp: float, cam_id: int, asked: FrameDict) -> None:
        """A set's poses for one camera, on inference's thread: the recorder hears whether poses come for the
        camera's image (the pose model asked, or the camera's own keypoints handed on), so a frame without a player
        does not wait."""
        posing: bool = self.settings.setup.pose.pose.enabled or any(has_points(frame) for frame in asked.values())
        self.video_recorder.expect_poses(cam_id, timestamp, bool(asked) and posing)

    def _on_crops(self, poses: FrameDict, crops: crop.CropImageDict) -> None:
        """The pose crops, written, on inference's thread, to the board, which keeps the latest: a player whose crop is
        None (its image dropped) keeps its last one."""
        last = self.board.get_crop_image
        self.board.set_crop_images({track_id: image if image.crop is not None else last(track_id) or image
                                    for track_id, image in crops.items()})

    def _record_poses(self, frames: FrameDict) -> None:
        """The RAW stage's poses, on the pose pipeline's thread, to the recorder as they are: their hand-over, stamped
        here; the recorder packs them on its own thread."""
        self.video_recorder.submit_poses(frames, time.perf_counter())

    def _update_drops(self, _now: float) -> None:
        """The panel's drops, counted where they happen."""
        cadence = self.settings.setup.cadence
        cadence.frame_sync_drops = self.frame_sync.dropped
        cadence.tracklet_sync_drops = self.tracklet_sync.dropped
        cadence.upload_drops = self.uploader.dropped
        cadence.pose_drops = self.settings.setup.pose.inference.dropped + self.settings.setup.pose.pose.dropped + self.pipeline.dropped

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
            'num_cams': self.settings.setup.camera.num_cams,
            'max_players': self.settings.setup.max_players,
            'fps': self.settings.setup.camera.fps,
            'track': self.settings.setup.tracker.to_dict(),
            'source': {'folder': sim.folder, 'start': sim.in_out[0], 'end': sim.in_out[1]}
                      if self.player else None,
        }

    def _update_poses(self, tick: Tick) -> None:
        """The light tick drives the pipeline's output domain (LERP) at the time the tick was paced for, so the
        LERP frames carry a regular stamp whatever the tick's lateness."""
        self.pipeline.update(Domain.OUTPUT, tick.deadline)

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
        self.inference.stop()
        self.pipeline.stop()
        self.chunk_timer.stop()
        self.video_recorder.stop()

        self.tracker.stop()
        self.tracker_journal.stop()
        self.osc_sound_sender.stop()
        self.state_machine.stop()
        self.osc_light_sender.stop()
        self.osc_sound_receiver.stop()
        self.udp_light_receiver.stop()
        self.conductor.stop()

        self.pose_estimator.stop()
        if self.person_detector is not None:
            self.person_detector.stop()

        for camera in self.cameras:
            camera.join(timeout=10)

        self.is_finished = True
