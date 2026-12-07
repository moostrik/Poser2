"""SMILE: a camera captures a face, an image generator turns it into a portrait, shown with music and lights,
and the grins of the visitors before play on the two walls of the sphere (README.md, SMILE.md)."""

from .cam import Camera
from .view import cover
from modules import recording
from modules.camera import CameraFrame, CameraSource, CameraTrackCodec, bgr_frame, replay, straight_image, oak4, vimba, webcam
from modules.perception import FaceDetectorModel, GpuImage, PerceptionHealth, SerialUploader
from modules.perception.face import FaceDetector
from .board import OnlineCell, RenderBoard
from .face import FACE_LANDMARKS_MAX_BATCH, FaceFinder, FaceObservations
from .render import SmileRender
from .sequence import CAMERA_STATES, AnimationType, AnimationTypeNames, GrinPlayer, Sequencer, SequenceMessage, SequenceType
from .comfy import Generator, GeneratorMessage, GeneratorState
from modules.inout import OscSender
from .audio import LaughterTest, MusicMap, laugh_files
from .credit import CreditLines
from .credit_scroll import CreditScroller
from .save import ClipSaver
from .lights import Lights
from .online import Online, http_base
from .player import OnlineCellMode, Player, online_cell_mode
from .paths import DATA
from . import sphere
from modules.settings import SettingsStore
from modules.panel import PanelServer
from .settings import Settings
from argparse import ArgumentParser, Namespace
from enum import Enum
from functools import partial
import logging
import time
import numpy as np

logger = logging.getLogger(__name__)

# a visitor the generator has not ended this long after its own limit (connection.job_timeout) is ended
# here: the generator answers by itself unless its thread is stuck, and then the flash would stay
VISITOR_MARGIN: float = 30.0
NO_CAMERA: str = 'no camera frames'

class CamType(Enum):
    VIMBA   = 2
    WEB     = 3
    OAK4    = 4


def parse_args(args: list[str]) -> Namespace:
    """The app's own arguments, after the launcher's: `launcher.py -app smile -fs -wc`."""
    parser: ArgumentParser = ArgumentParser(prog='launcher.py -app smile', description='SMILE')
    parser.add_argument('-dw',  '--width',          type=int,   default=1280,   help='image width (4:5 like the generated portraits; 1280 x 1024 is the display in portrait mode)')
    parser.add_argument('-dh',  '--height',         type=int,   default=1024,   help='image height')
    parser.add_argument('-wc',  '--webcam',         action='store_true',        help='use a webcam instead of the Vimba camera')
    parser.add_argument('-oak', '--oak4',           action='store_true',        help='use the OAK4 instead of the Vimba camera')
    parser.add_argument('-lm',  '--landscape',      action='store_true',        help='landscape instead of portrait mode')
    parser.add_argument('-fs',  '--fullscreen',     action='store_true',        help='open borderless fullscreen, the walls too (the installation) instead of the window modes of the settings file')
    return parser.parse_args(args)


class SmileMain():
    def __init__(self, simulation: bool = False, interface: bool = True, args: list[str] = []) -> None:
        self.is_running: bool = False
        self.is_finished: bool = False
        # the HTTP client's line per request to ComfyUI and the relay: dozens per visitor, of no use in the log
        logging.getLogger('urllib3').setLevel(logging.WARNING)
        options: Namespace = parse_args(args)
        self.width: int = round(options.width / 4) * 4
        self.height: int = round(options.height / 4) * 4
        self.portrait_mode: bool = not options.landscape
        if self.portrait_mode:
            self.width, self.height = self.height, self.width
        cam_type: CamType = CamType.OAK4 if options.oak4 else CamType.WEB if options.webcam else CamType.VIMBA
        fullscreen: bool = options.fullscreen

        # SETTINGS
        self.settings = Settings()
        self.settings.setup.panel.port = 667
        self.store = SettingsStore(f'{DATA}/settings', fallback_name='Smile')
        self.store.load_default_files(self.settings)
        if not interface:
            self.settings.setup.panel.browser = False  # launcher override; the settings file cannot turn it back on
        if fullscreen:
            # the installation's start: borderless (exclusive fullscreen minimizes when a wall gets focus), the walls too
            for window in self.settings.setup.render.window.windows:
                window.fullscreen = True
        self.settings.initialize()
        self.panel_server = PanelServer(self.settings, self.settings.setup.panel, self.store, 'Smile', on_exit=self.stop)

        self.sequencer: Sequencer = Sequencer(self.settings.setup.sequence)
        # the generator fills the grin player with the grin frames, the render plays them on its own clock
        self.grin_player: GrinPlayer = GrinPlayer(self.settings.setup.sequence.grin)
        # what the app's threads make for the render, read at its tick
        self.board: RenderBoard = RenderBoard()
        self.render: SmileRender = SmileRender(self.board, self.settings.setup.render, self.settings.setup.render.window, self.settings.setup.walls,
                                               self.sequencer, self.grin_player, self.width, self.height)
        # the clip player of the sphere's walls: one pool for the 48 cells of the render's two walls
        self.clip_player: Player = Player(self.settings.setup.walls, list(self.render.walls),
                                          CreditLines(str(self.settings.setup.render.credit_lines)))
        self.generator: Generator = Generator(self.settings.setup.generator, self.grin_player)
        # the face crop is the image ComfyUI generates from, so it has the workflow's portrait size
        portrait_width, portrait_height = self.generator.workflow.portrait_size
        # the faces as the other apps find them: every camera frame uploaded (the render shows it from the board), the
        # faces found on the GPU while the camera states run, and smile's choice of a subject among them
        self.uploader: SerialUploader = SerialUploader()
        self.face_detector: FaceDetector = FaceDetector(FaceDetectorModel.SCRFD_10G, self.settings.setup.camera.face_detector,
                                                    FACE_LANDMARKS_MAX_BATCH, 1)     # smile's one camera
        self.perception_health: PerceptionHealth = PerceptionHealth([self.face_detector.meters], self.settings.setup.camera.perception_health)
        self.face_finder: FaceFinder =FaceFinder(self.settings.setup.camera.face, self.settings.setup.camera.face_detector, portrait_width, portrait_height,
                                           (self.width, self.height))

        # the camera device; the panel can switch to an image from input/ at any time. -sim plays a recording in its place
        self.recording_player: recording.Player | None = None
        self.camera_codec: CameraTrackCodec = CameraTrackCodec(depth=False)     # what the app records and plays: the device's color
        device: CameraSource
        if simulation:
            self.recording_player = recording.Player(self.settings.setup.camera.simulator, 1, self.camera_codec.headers, data_path=DATA)     # smile's one camera
            played = self.settings.setup.camera.replay
            device = replay.Camera(self.recording_player, self.camera_codec, None, played, played.sensor, played.imu,
                                   rotation=int(self.settings.setup.camera.rotation))
            device_name = 'replay'
        elif cam_type == CamType.VIMBA:
            # without the Vimba 6 SDK (VIMBA_HOME, VimbaC) the backend logs an error at start: no device, the image still works
            device = vimba.Camera(self.settings.setup.camera)
            device_name = 'vimba'
        elif cam_type == CamType.OAK4:
            device = oak4.Camera(self.settings.setup.camera.oak4, device=self.settings.setup.camera.oak4.device,
                                 imu=self.settings.setup.camera.oak4.imu, sensor=self.settings.setup.camera.oak4.sensor,
                                 reprojection=self.settings.setup.camera.oak4.reprojection)
            device_name = 'oak4'
        else:
            device = webcam.Camera(self.settings.setup.camera.webcam)
            device_name = 'webcam'
        self.camera: Camera = Camera(self.settings.setup.camera, device, device_name)
        # the device's frames as they came, recorded after the live path took them, in chunks the recorder splits
        self.recorder: recording.Recorder = recording.Recorder(self.settings.setup.camera.recorder, 1, [self.camera_codec], data_path=DATA)     # smile's one camera
        self.camera.add_device_frame_callback(partial(self.recorder.submit, self.camera_codec))

        self.music_map: MusicMap = MusicMap(self.settings.setup.audio, f'{DATA}/audio/music_map.json')
        self.osc: OscSender = OscSender(self.settings.setup.audio.osc, events=('/test_bang',))
        # the laughter test, stepped from sequence_callback: it lights the walls' cells and bangs Max
        self.laughter_test: LaughterTest = LaughterTest(self.settings.setup.audio, send=self.clip_player.light, bang=self._test_bang)
        # the name going round the walls while nobody is seen, planned here and handed to them every second
        self.credit_scroller: CreditScroller = CreditScroller(self.settings.setup.render, self.clip_player.scroll_loop)
        self._face_seen: float = time.perf_counter()    # the last qualifying face or visitor: the name waits from here
        self.clip_saver: ClipSaver =ClipSaver(self.settings.setup.sequence.saver, self.settings.setup.sequence.grin,
                                         lambda: str(self.settings.setup.render.credit_name))
        self._grin_saved: bool = False      # the visitor's grin was saved to its last frame
        self._saving: bool = False          # the visitor's files are open in the saver
        self._style_picked: bool = False    # the style of the next visitor is picked: until the flash
        self._judging: bool = False         # the camera states: the camera's frames go to the faces (the render's thread sets it)
        self._visitor_start: float | None = None    # the capture of the visitor the generator is working on
        self._flash_time: float = 0.0       # when the flash started: the music starts then (Max, the phone, the clip's sound)
        self.lights: Lights = Lights(self.settings.setup.artnet, f'{DATA}/artnet.json')
        # SMILE Online: a turn for someone outside when the room's eye is free, stepped from sequence_callback
        self.online: Online = Online(self.settings.setup.online, self.camera, self.sequencer, self.face_finder, self.render.grab,
                                     lambda: self.settings.setup.render.credit_name,
                                     lambda: (self.music_map.get_music_id(), self.music_map.track_path()),
                                     laughs=laugh_files, laughter=lambda: self.settings.setup.audio.laughter, pick=self.pick_style)
        self.clip_saver.add_saved_callback(self.online.on_saved)

        self._stopping: bool = False

    def start(self) -> None:
        self.recorder.start()
        self.camera.add_frame_callback(self.uploader.submit_frame)
        self.camera.start()
        if self.recording_player is not None:
            self.recording_player.start()       # after the replay camera hooked into it

        self.generator.add_message_callback(self._show_generator_message)
        self.generator.add_message_callback(self.generator_callback)
        self.generator.start()

        self.face_finder.add_frame_callback(self.face_callback)
        self.face_finder.add_frame_callback(self.board.set_faces)
        self.face_detector.add_face_callback(self.face_finder.submit)
        self.uploader.add_gpu_image_callback(self._judge_image)
        self.uploader.add_finished_gpu_image_callback(self.board.set_camera_image)
        self.face_finder.start()
        self.face_detector.start()
        self.uploader.start()
        self.clip_saver.start()

        self.osc.start()
        self.lights.start()

        self.panel_server.start()

        # last: the render's frames drive the sequencer, which drives everything else; the launcher runs it after start()
        self.render.add_exit_callback(self.stop)
        self.render.add_update_callback(self.camera.update)
        self.render.add_update_callback(self.face_detector.update)
        self.render.add_update_callback(self.perception_health.update)     # after the readout it reads
        self.sequencer.add_message_callback(self.sequence_callback)
        if any(window.enabled for window in self.settings.setup.render.window.windows[1:]):
            self.clip_player.start()
        else:
            logger.info('No wall window shown in the settings file (render.window.window_1, window_2): the clip player stays off')

        self.is_running = True
        # last: the model loads beside the camera; if it cannot load it raises, and the launcher stops the app
        self.face_detector.wait_ready()

    def stop(self) -> None:
        # called from the render window (Esc), the settings panel (Exit) and Ctrl+C; run once
        if self._stopping:
            return
        self._stopping = True

        # first: stops the sequencer callbacks
        steps = (self.sequencer.clear_message_callbacks, self.render.stop, self.clip_player.stop, self.sequencer.close,
                 self.online.stop, self.lights.stop, self.osc.stop,
                 *((self.recording_player.stop,) if self.recording_player is not None else ()),
                 self.camera.stop, self.recorder.stop,
                 self.generator.clear_message_callbacks, self.generator.stop,
                 self.uploader.stop, self.face_detector.stop,
                 self.face_finder.clear_frame_callbacks, self.face_finder.stop,
                 self.clip_saver.stop,
                 self.panel_server.stop)
        try:
            for step in steps:
                # a step that fails must not keep the others, or the process, from ending
                try:
                    step()
                except Exception:
                    logger.exception('Error while stopping (%s)', getattr(step, '__qualname__', step))
        finally:
            self.is_running = False
            self.is_finished = True

    def _test_bang(self, index: int, sample: int) -> None:
        """The laughter test's bang to Max: the screen's index and the sample, past the patch's gates."""
        self.osc.submit('/test_bang', (index, sample))

    def sequence_callback(self, message: SequenceMessage) -> None:
        seq: SequenceType = message.sequence_type
        ani: AnimationType = message.animation_type
        state: str = AnimationTypeNames[message.animation_type]
        now: float = message.timestamp      # the render frame's tick: every time this frame steps with

        # no visitor while the generator can't take a capture (ComfyUI not there, or still warming up):
        # the flash would hold until it can. The operator sees why on the image.
        # None either while the raw camera is shown: the sequence would run unseen behind it.
        # Nor while the laughter test runs: a visitor's state would close Max's laughter gate
        ready: bool = self.generator.ready
        self.sequencer.blocked = not ready or self.settings.setup.render.draw_camera or self.settings.setup.audio.laughter_test
        # the operator's line: the generator's reason first, then a camera that delivers no frames
        status: str | None = None if ready else self.generator.status
        if status is None and self.camera.stalled:
            status = NO_CAMERA
        self.board.set_status(status)
        self.board.set_warmup(self.generator.warmup)

        artnet_progress: float = message.progress
        if seq == SequenceType.TIMEOUT:
            artnet_progress = 1.0
        self.lights.set_progress(artnet_progress, ani)

        if seq == SequenceType.CAMERA_DETECT:
            self.pick_style()
        if seq == SequenceType.FLASH and message.initial:
            self._style_picked = False
            self._flash_time = now
        if seq == SequenceType.DIFF_LOOP and message.initial:
            # the grin starts playing: the share clip gets the track from the point the room hears now
            self.clip_saver.submit_share(self.music_map.track_path(), now - self._flash_time)

        audio = self.settings.setup.audio
        if audio.osc.enabled:
            progress: float = message.progress
            music_id: str = self.music_map.get_music_id()
            self.osc.submit('/music_id', music_id)
            self.osc.submit('/state', state)
            self.osc.submit('/progress', progress)
            # the Max panel's controls: the panel is their source, sent every frame like the others
            # so a Max that restarted follows it within a frame. int(): python-osc sends a bool as
            # OSC True/False, which Max's toggles do not take
            self.osc.submit('/sound', int(audio.sound))
            self.osc.submit('/music_volume', audio.music_volume)
            self.osc.submit('/laughter', int(audio.laughter))
            self.osc.submit('/laughter_volume', audio.laughter_volume)
            self.osc.submit('/laughter_offset', audio.laughter_offset)
            # the test closes the gate of the clips' laughs in the patch; its own bangs pass that gate
            self.osc.submit('/laughter_test', int(audio.laughter_test))
        # the laughter test steps on the frame's tick too (the lights on the walls, the test bangs to Max), as do the
        # scrolling name and the online turn: `perf_counter`, the walls' clock as well
        self.laughter_test.update(now)
        # and the scrolling name's passes; only after `credit_scroll_idle` s without a qualifying face (the finder sees
        # no frames during a visitor, who counts as one) and not while the test lights the screens
        if seq not in CAMERA_STATES:
            self._face_seen = now
        waiting: bool = now - self._face_seen < self.settings.setup.render.credit_scroll_idle
        self.credit_scroller.update(now, self.settings.setup.audio.laughter_test or waiting)
        # the online turn: it takes the camera when the room's eye is free, and the sequence runs as for a visitor inside
        self.online.update(now, message, ready, self.settings.setup.render.draw_camera or self.settings.setup.audio.laughter_test)
        self._online_cell()

        if seq == SequenceType.CAMERA_EMPTY and message.initial:
            self.face_finder.reset()

        # the camera states judge the camera's frames as they come (`_judge_image`)
        self._judging = SequenceType.CAMERA_EMPTY <= seq <= SequenceType.CAMERA_DETECT

        if seq == SequenceType.CAPTURE:
            # the last frame of the recording in which the face qualified; without one the view of the newest camera
            # frame, straightened, mirrored and fitted here, once
            cap_image: np.ndarray = cover(straight_image(bgr_frame(self.camera.frame())), self.width, self.height)
            portrait: np.ndarray | None = self.face_finder.best()
            if portrait is not None:
                cap_image = portrait
            else:
                logger.warning('No face for the capture, using the camera frame')

            if ready:
                self.generator.set_image(cap_image)
                self._visitor_start = now
            else:
                # ComfyUI went away during the flash: nobody would end it. The capture is the result
                logger.warning('Generator not ready at the capture, ending the visitor')
                self.sequencer.finish()
            # the capture is the first diffusion image too, until the generator sends one: without that, a failed
            # generation would blend the previous visitor's last frame in
            self.board.set_capture(cap_image)
            self.board.set_diffusion_image(cap_image)
            self.clip_saver.submit_open(cap_image, self.generator.style_current)
            self._saving = True
            self._grin_saved = False
            # a test run on images: the next visitor is the next file
            self.camera.next_image()

        self._limit_visitor(seq, now)

        if seq == SequenceType.TIMEOUT:
            if message.initial == True and self._saving:
                # still open here: a failed or stopped visitor has no complete grin, its folder is not kept
                self._saving = False
                self.clip_saver.submit_close(keep=self._grin_saved)

        if seq == SequenceType.RESET:
            self.generator.interrupt()
            if self._saving:
                # a reset before the result: the visitor's files are not kept
                self._saving = False
                self.clip_saver.submit_close(keep=False)

    def _online_cell(self) -> None:
        """The online cell of the walls, every frame: the screen `online.screen` shows the QR code to the phone
        page while SMILE Online waits for someone, the main screen during a turn, a clip like any cell otherwise."""
        online = self.settings.setup.online
        screen: int = int(online.screen)
        mode: OnlineCellMode = OnlineCellMode.CLIP
        wall = cell = 0
        pass_value: str = self.online.pass_value
        if 1 <= screen <= sphere.SCREENS:
            wall, cell = sphere.cell_of_screen(screen)
            # the card waits for the relay's pass: a code without one would open the expired page
            mode = online_cell_mode(bool(online.enabled), self.online.connected and bool(pass_value), self.online.showing)
        self.clip_player.online_cell = wall * sphere.CELLS + cell if mode != OnlineCellMode.CLIP else None
        page: str = str(online.page).strip() or http_base(str(online.relay)) + '/'
        if pass_value:
            page += ('&' if '?' in page else '?') + 'pass=' + pass_value
        self.board.set_online_cell(OnlineCell(wall, cell, mode, page) if mode != OnlineCellMode.CLIP else None)

    def _limit_visitor(self, seq: SequenceType, now: float) -> None:
        """End a visitor the generator did not end: it does so itself at connection.job_timeout, so
        this only acts when its thread is stuck. Without it the flash, or the portrait, would stay."""
        if self._visitor_start is None:
            return
        grin = self.settings.setup.generator.grin
        if not (SequenceType.CAPTURE <= seq <= SequenceType.DIFF_LOOP):
            self._visitor_start = None      # ended
        elif grin.loop or grin.still:
            self._visitor_start = now       # testing: the grin goes round until both are off
        elif now - self._visitor_start > self.settings.setup.generator.connection.job_timeout + VISITOR_MARGIN:
            logger.error('The generator did not end the visitor after %.0f s, ending it', now - self._visitor_start)
            self._visitor_start = None
            self.generator.interrupt()
            self.sequencer.finish()

    def pick_style(self) -> None:
        """One style per visitor; the style id also picks the music. Picked when a
        face starts charging (an online turn picks at its start), so the music player has the track loaded
        at the flash; a charge that drains and starts again keeps it."""
        if not self._style_picked:
            self._style_picked = True
            style_id: str = self.generator.next_style()
            self.music_map.set_style(style_id)

    def _judge_image(self, image: GpuImage) -> None:
        """An uploaded camera frame, on the uploader's thread: to the faces while the camera states run. Only new
        frames come, so a camera that stopped stops charging."""
        if self._judging:
            self.face_detector.submit(image)

    def _show_generator_message(self, message: GeneratorMessage) -> None:
        """A generator message, on its thread: its image to the board first, so the render takes it no later than the
        frame the new state starts, then the sequence's step (the capture's depth starts the reveal)."""
        if message.state == GeneratorState.CAM_DEPTH:
            if message.image is not None:
                self.board.set_capture_depth(message.image)
            self.sequencer.start_reveal()
        elif message.state == GeneratorState.DIFFUSION:
            if message.image is not None:
                self.board.set_diffusion_image(message.image)
            self.sequencer.set_sequence(SequenceType.DIFFUSION)
            self.sequencer.set_diffusion_progress(message.progress)
        elif message.state == GeneratorState.IDLE:
            if message.image is not None:
                self.board.set_diffusion_depth(message.image)
            self.sequencer.finish()

    def face_callback(self, frame: FaceObservations) -> None:
        # the sequencer charges toward the flash while the face qualifies
        self.sequencer.set_face(frame.qualified, frame.timestamp)
        if frame.qualified:
            self._face_seen = frame.timestamp
        self.online.on_face(frame)

    def generator_callback(self, message: GeneratorMessage) -> None:
        # a visitor's recording: the portrait still and the grin clip (not the step previews)
        if message.image is None:
            return
        # the grin loop and still are for testing: their frames would fill the clip without end
        grin = self.settings.setup.generator.grin
        if message.state == GeneratorState.DIFF_LOOP and (grin.loop or grin.still):
            return
        if message.state == GeneratorState.DIFFUSION and message.final:
            # the record first: it goes into the portrait and the clip
            self.clip_saver.submit_record(self.generator.record())
            self.clip_saver.submit_portrait(message.image)
        if message.state == GeneratorState.DIFF_LOOP:
            self.clip_saver.submit_frame(message.image)
            if message.progress >= 1.0 and not self._grin_saved:
                # the grin is complete: the recording closes now, while the grin still plays on the screens,
                # so the share clip is built and on its way to a visitor outside before the turn is over
                self._grin_saved = True
                if self._saving:
                    self._saving = False
                    self.clip_saver.submit_close(keep=True)

