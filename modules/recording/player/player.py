"""Plays a folder of camera recordings: every camera's chunks in step on one clock, the recorded time
(`PlayClock`), each frame handed over at its recorded capture, a frame's tracks
together (`FrameHandOver`), between in and out markers on the timeline, and the panel's playback
readouts. It feeds a source (the oak `Camera` with clips, or the replay camera) with `Capture`s. A chunk is a file
per track (`chunk`), or a color clip of before. The
app names the tracks it needs in the constructor, as the headers its producers record; they only choose what is
decoded. A track the folder lacks plays as never arriving, and only the part that uses it judges whether that matters
(a `TrackReplay` writes its fault here, `set_fault`). The player's health is amber with the reason while a fault is
set: its own, a chunk refused or unreadable, or a replay's; a folder that opens clears them. A chunk's readers are `ChunkReaders`; the folders, their
markers and the timeline are `RecordingFolder` and `Timeline`.

Each folder keeps its own markers (`RecordingFolder`). Dragging one pauses playback and shows the frame under it, the newest one
asked for as fast as a frame can be fetched; letting go plays from the in marker. Pressing the bar
beside them moves only the playhead: playback goes on from there, and a place outside the markers
shows its frame and plays from the in marker.

A pause holds the play's clock (`PlayClock.hold`): its readers hand nothing more over, and the end of the pause plays
on from the held frame, the clock moved on by the paused time. A step, back or forward, and a seek while paused show
one frame of every camera, the way a scrub does, and stay paused; a step while playing pauses. A seek goes to a
fraction of the timeline (`seek`) or to camera 0's frame number on it (`seek_frame`). With `back_buffer` on, a step to
a moment of the last `back_buffer_length` seconds handed over is served from memory (`BackBuffer`), not a seek."""

import logging
from dataclasses import dataclass
from threading import Thread, Event, Lock
from pathlib import Path
from typing import Callable, TypeAlias
from enum import IntEnum, auto
from queue import Queue, Empty
from time import perf_counter

from modules.settings import BaseSettings, Field, Widget
from modules.utils import Broadcast, DropWarning, Verdict, Waker
from modules.video import Hardware

from ..capture import CaptureCallback
from ..chunk import CaptureLine
from ..track import TrackHeader
from .chunk_readers import ChunkReaders, Decoding
from .recording_folder import RecordingFolder, Timeline, locate
from .frame_hand_over import FrameHandOver
from .back_buffer import BackBuffer

logger = logging.getLogger(__name__)


class PlayerSettings(BaseSettings):
    reason:             Field[str]              = Field("", access=Field.DISPLAY, visible=False, description="Why the recording does not play as recorded")
    health:             Field[Verdict]          = Field(Verdict.GREY, access=Field.DISPLAY, widget=Widget.status, block=True, reason=reason,
                                                        description="Green while a folder is open without a fault, amber when a chunk or a replay finds one")
    start:              Field[bool]             = Field(False, widget=Widget.button, block=True, description="Start playback")
    stop:               Field[bool]             = Field(False, widget=Widget.button, description="Stop playback")
    pause:              Field[bool]             = Field(False, widget=Widget.switch, saved=False, description="Hold playback on its frame")
    fps:               Field[float]            = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Frame rate of the playhead and of untimed clips (fps)")
    back_buffer:        Field[bool]             = Field(False, access=Field.INIT, visible=False, description="Keep the frames played last, to step back to")
    back_buffer_length: Field[float]            = Field(10.0, min=0.1, max=60.0, access=Field.INIT, visible=False, description="Length of the back buffer (s)")
    available_folders:  Field[list[str]]        = Field([""], access=Field.DISPLAY, visible=False, description="Available recording folders")
    folder:             Field[str]              = Field("", widget=Widget.text_select, options=available_folders, description="Recording folder")
    refresh:            Field[bool]             = Field(False, widget=Widget.button, description="Refresh recording folders")
    playhead:           Field[list[float]]      = Field([0.0, 0.0], access=Field.DISPLAY, visible=False, description="Playhead and length of the recording (s)")
    scrub:              Field[float]            = Field(-1.0, visible=False, saved=False, description="Where the dragged marker is, as a fraction of the length; -1 when none is")
    seek:               Field[float]            = Field(-1.0, visible=False, saved=False, description="Where the bar was pressed, as a fraction of the length; -1 otherwise")
    seek_frame:         Field[int]              = Field(-1, visible=False, saved=False, description="Camera 0's frame to go to, on the timeline; -1 otherwise")
    in_out:             Field[list[float]]      = Field([0.0, 1.0], widget=Widget.timeline, options=playhead, drag=scrub, seek=seek, saved=False, label="In / Out", block=True,
                                                        description="In and out markers, fractions of the length (0-1); kept per recording")
    keep_markers:       Field[bool]             = Field(True, access=Field.INIT, visible=False, description="Keep the in and out markers per recording, in its in_out.json")
    step_back:          Field[bool]             = Field(False, widget=Widget.button, block=True, description="Show the frame before, paused")
    step:               Field[bool]             = Field(False, widget=Widget.button, description="Show the next frame, paused")
    current_chunk:      Field[int]              = Field(0, access=Field.DISPLAY, block=True, description="Current chunk")
    max_chunks:         Field[int]              = Field(0, access=Field.DISPLAY, description="Total chunks")
    video_path:         Field[str]              = Field("recordings", access=Field.INIT, block=True, description="Video recordings directory")
    video_decoder:      Field[Hardware]         = Field(Hardware.iGPU, access=Field.INIT, description="The chip the video is decoded on")


PASS: float = 0.01      # s the player's thread waits at most between passes: it looks whether its readers loaded or ended

# Playback (re)starting at the in marker: the first play of a folder and every loop, not a scrub.
LoopCallback: TypeAlias = Callable[[], None]
# Playback starting somewhere that does not follow what played.
JumpCallback: TypeAlias = Callable[[], None]


class State(IntEnum):
    IDLE = auto()
    LOAD = auto()
    LOADING = auto()
    PLAYING = auto()
    STOP = auto()
    STOPPING = auto()
    SCRUB = auto()
    SEEKING = auto()
    SHOWING = auto()        # one frame of every camera loads, to be shown paused
    PAUSED = auto()

class MessageType(IntEnum):
    START = auto()
    STOP = auto()
    SCRUB = auto()
    RESUME = auto()
    SEEK = auto()
    PAUSE = auto()
    PLAY = auto()
    STEP = auto()
    MARKERS = auto()

@dataclass(frozen=True)
class Message:
    """A message to the player's thread: its kind, the folder for a start, whether to probe that folder first, and a
    step's frames or a seek's frame (-1 for a seek by fraction)."""
    kind: MessageType
    value: str = ''
    prepare: bool = False
    frames: int = -1

# The states a pause, a step and a seek act in: a folder plays, or is paused
TRANSPORT: tuple[State, ...] = (State.LOAD, State.LOADING, State.PLAYING, State.SEEKING, State.SHOWING, State.PAUSED)


class Player(Thread):
    def __init__(self, settings: PlayerSettings, num_cams: int, needs: list[TrackHeader], data_path: str = "",
                 gray: bool = False, nv12: bool = False) -> None:
        """``needs``: the headers of the tracks the app plays, its producers' (`TrackCodec.headers`); a capture holds
        only those. ``gray``: the consuming pipeline is mono, so color decodes straight to gray. ``nv12``: color
        decodes to packed NV12, as a camera delivers it to an uploader that converts on the GPU (and half the bytes of
        BGR)."""
        super().__init__()
        self.settings: PlayerSettings = settings
        self.data_path: str = data_path
        self.gray: bool = gray
        self.nv12: bool = nv12 and not gray
        self.num_cams: int = num_cams
        self.needs: list[TrackHeader] = list(needs)
        self.fps: float = settings.fps

        self.running: bool = False
        self.state_messages: Queue[Message] = Queue()
        self.stop_event = Event()
        self._waker: Waker = Waker()        # set by a message; the readers' loads and ends are seen at the next pass

        self.play_chunk: int = -1
        self.load_chunk: int = -1
        self.scrub_target: float = -1.0     # where the dragged marker is,
        self.scrub_shown: float = -1.0      # and the last place a frame was fetched for
        self.seek_target: float = 0.0       # where the bar was pressed,
        self.seek_outside: bool = False     # and whether that is outside the markers
        self.paused: bool = False           # on the player's thread: a pause holds what plays
        self.paused_place: int = 0          # camera 0's frame on the timeline a step or a paused seek showed last
        self._starts_at: int = 0            # camera 0's frame on the timeline the readers loading last start at
        self.last_chunk: int = 0            # the last chunk's number of the folder asked to play
        self.timeline: Timeline = Timeline()
        self.load_folder: str = ''
        self._faults: dict[str, str] = {}           # each fault set since the folder opened, by who found it
        self._faults_lock: Lock = Lock()
        self.active_folder: str = ''        # folder we currently intend to play ('' = stopped)
        self._loading_markers: bool = False   # a load writes `in_out`: not a move to save

        self.folders: dict[str, RecordingFolder] = RecordingFolder.find(Path(data_path) / settings.video_path)
        self.settings.available_folders = list(self.folders.keys())

        self.decoder: Hardware = settings.video_decoder

        self.loading: ChunkReaders | None = None        # the readers of the chunk being loaded,
        self.playing: ChunkReaders | None = None        # of the one playing,
        self.ending: ChunkReaders | None = None         # of the one before it, its last frames while the next plays,
        self.closing: list[ChunkReaders] = []           # and of those stopped, until their threads end
        self._skipped: set[int] = set()                 # the chunks skipped since one last played
        self.known: ChunkReaders | None = None          # the last chunk played: its lines for a seek after a stop
        self.hand_over: FrameHandOver = FrameHandOver()
        self.back_buffer: BackBuffer | None = None      # the captures handed over last, with `back_buffer` on
        if settings.back_buffer:
            self.back_buffer = BackBuffer(settings.back_buffer_length, self.fps, num_cams)
            self.hand_over.add_capture_callback(self.back_buffer.add)
        self._drop_warning: DropWarning = DropWarning("Player frames")    # the hand-over's drops, warned of as a stage's

        self.playback_lock: Lock = Lock()
        self._loop_callbacks: Broadcast[[]] = Broadcast(name='Player loop')
        self._jump_callbacks: Broadcast[[]] = Broadcast(name='Player jump')
        self._gui_update_time: float = 0.0

        # Bind player settings callbacks
        self.settings.bind(PlayerSettings.start, self._on_start)
        self.settings.bind(PlayerSettings.stop, self._on_stop)
        self.settings.bind(PlayerSettings.folder, self._on_folder_changed)
        self.settings.bind(PlayerSettings.in_out, self._on_in_out)
        self.settings.bind(PlayerSettings.scrub, self._on_scrub)
        self.settings.bind(PlayerSettings.seek, self._on_seek)
        self.settings.bind(PlayerSettings.seek_frame, self._on_seek_frame)
        self.settings.bind(PlayerSettings.pause, self._on_pause)
        self.settings.bind(PlayerSettings.step, self._on_step)
        self.settings.bind(PlayerSettings.step_back, self._on_step_back)
        self.settings.bind(PlayerSettings.refresh, self._on_refresh_path)

    def stop(self) -> None:
        self._set_play_chunk(-1)
        self.stop_event.set()
        self._send(Message(MessageType.STOP))
        self.join()
        self.settings.unbind(PlayerSettings.start, self._on_start)
        self.settings.unbind(PlayerSettings.stop, self._on_stop)
        self.settings.unbind(PlayerSettings.folder, self._on_folder_changed)
        self.settings.unbind(PlayerSettings.in_out, self._on_in_out)
        self.settings.unbind(PlayerSettings.scrub, self._on_scrub)
        self.settings.unbind(PlayerSettings.seek, self._on_seek)
        self.settings.unbind(PlayerSettings.seek_frame, self._on_seek_frame)
        self.settings.unbind(PlayerSettings.pause, self._on_pause)
        self.settings.unbind(PlayerSettings.step, self._on_step)
        self.settings.unbind(PlayerSettings.step_back, self._on_step_back)
        self.settings.unbind(PlayerSettings.refresh, self._on_refresh_path)
        self._waker.close()

    def _send(self, message: Message) -> None:
        """A message to the player's thread, which it wakes."""
        self.state_messages.put(message)
        self._waker.set()

    def run(self) -> None:
        """The player's thread: a pass at most every `PASS`, or at a wake. A pass takes one message, skips what
        cannot play, does the work of the state it is in, retires a chunk that ended and closes the readers that
        stopped."""
        state: State = State.IDLE
        self.running = True
        self._auto_start()
        while self.running:
            try:
                message: Message | None = self._next_message()
                if message is not None:
                    state = self._handle(state, message)
                state = self._skip_unplayable(state)
                state = self._advance(state)
                if self._retire() and state == State.PLAYING:
                    self._load()
                self._clean()
                self._update_readouts()
                if self.stop_event.is_set() and state == State.IDLE:
                    self.running = False
            except Exception:
                logger.exception("Player error")
            self._waker.wait(perf_counter() + PASS)

    def _auto_start(self) -> None:
        """The folder of the settings file plays, when it is there."""
        folder = self.settings.folder
        if folder and folder in self.folders:
            self.play(True, folder, prepare=True)
        elif folder:
            logger.warning(f"The player's folder '{folder}' is not in {self.data_path}/{self.settings.video_path}: nothing plays until one is picked")
        else:
            logger.warning("The player's folder is not set in the settings file: nothing plays until one is picked")

    def _next_message(self) -> Message | None:
        try:
            return self.state_messages.get(block=False)
        except Empty:
            return None

    # ── The messages: what one does in a state, and the state after it ─

    def _handle(self, state: State, message: Message) -> State:
        match message.kind:
            case MessageType.START:
                return self._handle_start(message)
            case MessageType.STOP:
                return self._handle_stop()
            case MessageType.SCRUB:
                return self._handle_scrub(state)
            case MessageType.RESUME:
                return self._handle_resume(state)
            case MessageType.SEEK:
                return self._handle_seek(state, message)
            case MessageType.PAUSE:
                return self._handle_pause(state)
            case MessageType.PLAY:
                return self._handle_play(state)
            case MessageType.MARKERS:
                return self._handle_markers(state, message)
            case MessageType.STEP:
                return self._handle_step(state, message)

    def _handle_start(self, message: Message) -> State:
        if message.prepare:
            self._prepare_folder(message.value)
        self.hand_over.take_dropped()
        self._skipped.clear()
        if self.back_buffer is not None:
            self.back_buffer.clear()
        self._set_load_folder(message.value)
        self._set_load_chunk(-1)
        self._set_play_chunk(-1)
        return State.LOAD

    def _handle_stop(self) -> State:
        if self.back_buffer is not None:
            self.back_buffer.clear()
        return State.STOP

    def _handle_scrub(self, state: State) -> State:
        if state not in TRANSPORT or state == State.SEEKING:
            return state
        self._stop()
        self.scrub_shown = -1.0
        return State.SCRUB

    def _handle_resume(self, state: State) -> State:
        """A marker let go: paused, the frame under it stays; else play starts at the in marker."""
        if state != State.SCRUB:
            return state
        if self.paused:
            with self.playback_lock:
                scrubbed: float = self.scrub_target
            scrubbed_place: int = self._timeline().place(scrubbed)
            with self.playback_lock:
                self.paused_place = scrubbed_place
            return State.PAUSED
        self._set_load_chunk(-1)
        self._set_play_chunk(-1)
        return State.LOAD

    def _handle_seek(self, state: State, message: Message) -> State:
        if state not in TRANSPORT:
            return state
        with self.playback_lock:
            target: float = self.seek_target
        place: int = message.frames if message.frames >= 0 else self._timeline().place(target)
        if self.paused:
            return self._show(place)
        self._stop()
        self._load_from(place)
        return State.SEEKING

    def _handle_pause(self, state: State) -> State:
        self.paused = True
        return self._pause(state) if state in TRANSPORT else state

    def _handle_play(self, state: State) -> State:
        self.paused = False
        return self._play_on(state) if state in (State.PAUSED, State.SHOWING) else state

    def _handle_markers(self, state: State, message: Message) -> State:
        """The markers moved while playing: a playhead outside them loops to in at once; an out marker moved makes the
        readers load again, as they run to the old one."""
        if state != State.PLAYING:
            return state
        place: int = self._place_shown(state)
        timeline: Timeline = self._timeline()
        outside: bool = not timeline.within_markers(place)
        if not outside and message.frames != 1:
            return state
        if outside:
            place = timeline.global_frame(timeline.start_chunk, timeline.start_offset)
        self._stop()
        self._load_from(place)
        return State.SEEKING

    def _handle_step(self, state: State, message: Message) -> State:
        if state not in TRANSPORT:
            return state
        place: int = self._place_shown(state) + message.frames
        if not self.paused:
            self.paused = True
            self.settings.pause = True          # a step pauses, as the panel shows
        if state == State.PLAYING:
            state = self._pause(state)
            place = self._place_shown(state) + message.frames
        if message.frames == 1 and state == State.PAUSED and self._step_on():
            return state
        return State.PAUSED if self._show_held(place) else self._show(place)

    # ── The states: the work of the one the pass is in ─────────────────

    def _advance(self, state: State) -> State:
        """The work of `state`, in this order, as one pass can cross states (LOAD to LOADING). The state after it."""
        if state == State.SHOWING:
            state = self._update_showing()
        if state == State.SEEKING:
            state = self._update_seeking()
        if state == State.SCRUB:
            self._update_scrub()
        if state == State.LOAD:
            state = self._update_load()
        if state == State.LOADING:
            state = self._update_loading()
        if state == State.PLAYING:
            self._update_playing()
        if state == State.STOP:
            state = self._update_stop()
        if state == State.STOPPING:
            state = self._update_stopping()
        return state

    def _update_showing(self) -> State:
        if not self._finished_loading():
            return State.SHOWING
        self._start(loop=False, show=True)
        return State.PAUSED

    def _update_seeking(self) -> State:
        if not self._finished_loading():
            return State.SEEKING
        self._start(loop=False)
        if self.seek_outside:
            self._set_load_chunk(self._timeline().start_chunk - 1)      # so the next load is the in marker's
        self._load()
        return State.PLAYING

    def _update_load(self) -> State:
        """Paused, the in marker's frame shows; else what plays stops and the in marker's chunk loads."""
        if self.paused:
            timeline: Timeline = self._timeline()
            return self._show(timeline.global_frame(timeline.start_chunk, timeline.start_offset))
        self._stop()
        self._load()
        return State.LOADING

    def _update_loading(self) -> State:
        if not self._finished_loading():
            return State.LOADING
        self._start()
        self._load()
        return State.PLAYING

    def _update_playing(self) -> None:
        """The next chunk follows the playing one, or starts once it has ended."""
        if self._follows() and self._finished_loading():
            self._follow()
        if self._finished_playing() and self._finished_loading():
            self._start(follows=not self.seek_outside)
            self.seek_outside = False
            self._load()

    def _update_stop(self) -> State:
        self._stop()
        self._reset_readouts()
        return State.STOPPING

    def _update_stopping(self) -> State:
        return State.IDLE if self._finished_stopping() else State.STOPPING

    # ── The chunks' readers ───────────────────────────────────────────

    def _load(self) -> None:
        """The readers of the next chunk between the markers, wrapping to the in marker's."""
        timeline: Timeline = self._timeline()
        chunk: int = self._get_load_chunk() + 1
        if chunk > timeline.end_chunk or chunk < timeline.start_chunk:
            chunk = timeline.start_chunk
        self._set_load_chunk(chunk)
        self._load_chunk(timeline.start_offset if chunk == timeline.start_chunk else 0,
                         timeline.end_offset if chunk == timeline.end_chunk else None)

    def _load_chunk(self, lo: int, hi: int | None) -> None:
        """The readers of the load chunk's frames `lo` up to `hi`."""
        known: ChunkReaders | None = self.playing or self.loading or self.known
        self._starts_at = self._timeline().global_frame(self._get_load_chunk(), lo)
        decoding = Decoding(self.gray, self.nv12, self.decoder, self.fps)
        self.loading = ChunkReaders(self.folders[self.load_folder], self._get_load_chunk(), lo, hi, self.num_cams, self.needs,
                                    self.hand_over.submit_frame, decoding, known)
        for c, why in self.loading.refused.items():
            self.set_fault(f'camera {c} chunk {self.loading.chunk}', f'camera {c} chunk {self.loading.chunk}: {why}')

    def _skip_unplayable(self, state: State) -> State:
        """What was loaded without the app's first picture track is skipped: the markers' next chunk loads, or the player stops when none
        of them can play; a scrub shows nothing of it. The state after it."""
        readers: ChunkReaders | None = self.loading
        if readers is None or not readers.loaded():
            return state
        if readers.ready or readers.make_ready():
            return state
        logger.error('Chunk %d of %s is skipped: no picture to play', readers.chunk, readers.folder.name)
        readers.stop()
        self.closing.append(readers)
        self.loading = None
        if state in (State.SCRUB, State.SHOWING):
            return state
        self.seek_outside = False
        self._skipped.add(readers.chunk)
        timeline: Timeline = self._timeline()
        if self._skipped.issuperset(range(timeline.start_chunk, timeline.end_chunk + 1)):
            logger.error('%s stops: none of its chunks between the markers can play', readers.folder.name)
            self.active_folder = ''
            return State.STOP
        self._load()
        return state

    def _start(self, loop: bool = True, follows: bool = False, show: bool = False) -> None:
        """Play what is loaded. ``loop``: the loop callbacks may hear of it, at the in marker. ``follows``: it is
        what comes after the one that played, the next chunk or the loop's first: its clock carries the playing one's on,
        and no jump is told. ``show``: only its first frame goes out, and it holds after it (`_show`)."""
        before: ChunkReaders | None = self.playing
        if before is not None:
            before.stop()
            self.closing.append(before)
            self.known = before
        self._close_ending()
        readers: ChunkReaders | None = self.loading
        self.loading = None
        self.playing = readers
        self._skipped.clear()
        runs_on: bool = follows and before is not None and readers is not None and readers.chunk == before.chunk + 1
        loops: bool = follows and before is not None and readers is not None and readers.chunk <= before.chunk
        self._set_play_chunk(readers.chunk if readers is not None else -1)
        self.hand_over.start(readers, follows)

        if not runs_on and not loops:
            if self.back_buffer is not None:
                self.back_buffer.new_play()
            self._jump_callbacks()

        if readers is not None:
            if runs_on:
                assert before is not None
                readers.clock.carry_on(before.clock, perf_counter())
            elif loops:
                assert before is not None
                readers.clock.loop_on(before.clock, before.period, perf_counter())
            else:
                readers.clock.start(perf_counter())     # last: a frame is due at its capture, the first one now
            first: CaptureLine | None = readers.capture_line(0, readers.first.get(0, 0))
            if show and first is not None:
                readers.clock.step(first.timestamp, readers.period / 2.0, perf_counter())
            readers.play()

        if readers is not None and readers.chunk == self._timeline().start_chunk and loop:
            self._loop_callbacks()

    def _follows(self) -> bool:
        """The one loading is the next chunk in the recording after the one playing: it starts as soon as it is
        loaded, its readers holding each frame until its moment, so every camera's first frame of it is there on
        time, whichever camera's chunk ends first. Chunks without recorded times have no moment to hold a frame to:
        the next one starts once the playing one has ended."""
        playing, loading = self.playing, self.loading
        return (playing is not None and loading is not None and self.ending is None and not self.seek_outside and not playing.finished()
                and loading.folder is playing.folder and loading.chunk == playing.chunk + 1
                and playing.clock.has_times and loading.clock.has_times)

    def _follow(self) -> None:
        """Play the loaded next chunk on the playing one's clock, carried on, beside the playing one's rest; the
        chunk after it loads once the playing one has ended."""
        before: ChunkReaders | None = self.playing
        readers: ChunkReaders | None = self.loading
        assert before is not None and readers is not None
        self.loading = None
        self.ending = before
        self.playing = readers
        self._skipped.clear()
        self._set_play_chunk(readers.chunk)
        readers.clock.carry_on(before.clock, perf_counter())
        self.hand_over.follow(readers)
        readers.play()

    def _retire(self) -> bool:
        """The chunk ending, once all its readers have ended: no more of its frames go out. Whether it ended now."""
        if self.ending is not None and self.ending.finished():
            self._close_ending()
            return True
        return False

    def _close_ending(self) -> None:
        ending: ChunkReaders | None = self.ending
        if ending is None:
            return
        self.ending = None
        self.hand_over.retire(ending)
        ending.stop()
        self.closing.append(ending)

    def _update_scrub(self) -> None:
        """Show one frame of the dragged position through the normal readers, then the newest
        position by then: a drag outruns the fetching, and the frames between do not matter."""
        if self.loading is not None:
            if self._finished_loading():
                self._start(loop=False)
            return
        with self.playback_lock:
            target: float = self.scrub_target
        timeline: Timeline = self._timeline()
        if target == self.scrub_shown or timeline.total <= 0 or not self._finished_playing():
            return
        self.scrub_shown = target
        chunk, frame = locate(timeline.chunk_frames, timeline.place(target))
        self._set_load_chunk(chunk)
        self._load_chunk(frame, frame + 1)

    def _load_from(self, place: int) -> None:
        """The readers from camera 0's frame `place` on the timeline, up to the out marker. Outside the markers there
        is only that frame to play."""
        timeline: Timeline = self._timeline()
        if timeline.total <= 0:
            return
        place = min(max(place, 0), timeline.total - 1)
        chunk, frame = locate(timeline.chunk_frames, place)
        self.seek_outside = not timeline.within_markers(place)
        self._set_load_chunk(chunk)
        if self.seek_outside:
            self._load_chunk(frame, frame + 1)
        else:
            self._load_chunk(frame, timeline.end_offset if chunk == timeline.end_chunk else None)

    # ── Pause and step ────────────────────────────────────────────────

    def _show(self, place: int) -> State:
        """Camera 0's frame `place` on the timeline and every camera's of its moment, shown paused: what plays stops,
        and readers from there to the chunk's end load, to hand over that frame and hold after it, so a step forward
        is the next frame they decoded (`_step_on`). A chunk without recorded times has no moment to hold to: its
        readers read that one frame. The state after it."""
        timeline: Timeline = self._timeline()
        if timeline.total <= 0:
            return State.PAUSED
        place = min(max(place, 0), timeline.total - 1)
        self._stop()
        with self.playback_lock:
            self.paused_place = place
        chunk, frame = locate(timeline.chunk_frames, place)
        self._set_load_chunk(chunk)
        self._load_chunk(frame, timeline.end_offset if chunk == timeline.end_chunk and timeline.within_markers(place) else None)
        loading: ChunkReaders | None = self.loading
        if loading is not None and not loading.clock.has_times:
            self._stop()
            self._load_chunk(frame, frame + 1)
        return State.SHOWING

    def _show_held(self, place: int) -> bool:
        """Camera 0's frame `place` on the timeline and every camera's of its moment, shown paused from the back
        buffer: what plays stops, and the captures held go out again on a new clock. Whether the buffer held them."""
        timeline: Timeline = self._timeline()
        if self.back_buffer is None or not 0 <= place < timeline.total:
            return False
        chunk, frame = locate(timeline.chunk_frames, place)
        captures = self.back_buffer.moment(chunk, frame, perf_counter())
        if captures is None:
            return False
        self._stop()
        self._jump_callbacks()
        with self.playback_lock:
            self.paused_place = place
        self.hand_over.resend(captures)
        self.settings.current_chunk = chunk
        self.settings.playhead = [place / self.fps, timeline.total / self.fps]
        return True

    def _step_on(self) -> bool:
        """A step forward on the held readers: every camera's next frame of the moment after the one shown goes out
        at once, decoded already, and the clock holds after it. Whether it could: the readers are held, and the frame
        is theirs."""
        playing: ChunkReaders | None = self.playing
        if playing is None or not playing.clock.paused() or playing.finished():
            return False
        timeline: Timeline = self._timeline()
        with self.playback_lock:
            place: int = self.paused_place + 1
        if place >= timeline.total:
            return False
        chunk, frame = locate(timeline.chunk_frames, place)
        line: CaptureLine | None = playing.capture_line(0, frame) if chunk == playing.chunk else None
        if line is None:
            return False
        with self.playback_lock:
            self.paused_place = place
        playing.clock.step(line.timestamp, playing.period / 2.0, perf_counter())
        playing.wake()
        return True

    def _pause(self, state: State) -> State:
        """What plays holds on the frame it handed over last; what loads to play shows its first frame instead. The
        state after it."""
        playing: ChunkReaders | None = self.playing
        if state == State.PLAYING and playing is not None:
            playing.clock.hold(perf_counter())     # shared by the chunk ending, if any
            for readers in (playing, self.ending):
                if readers is not None:
                    readers.wake()
            shown: tuple[int, int] | None = self.hand_over.handed_over(0)
            if shown is not None:
                place: int = self._timeline().global_frame(*shown)
                with self.playback_lock:
                    self.paused_place = place
                line: CaptureLine | None = playing.capture_line(0, shown[1]) if shown[0] == playing.chunk else None
                if line is not None:        # every other camera on to the frame of camera 0's moment, as a step lands
                    playing.clock.step(line.timestamp, playing.period / 2.0, perf_counter())
                    playing.wake()
            return State.PAUSED
        if state in (State.PAUSED, State.SHOWING):
            return state
        return self._show(self._starts_at)

    def _play_on(self, state: State) -> State:
        """The pause ends: held readers go on from the held frame; after a scrub, play starts at the frame after the
        one shown. The state after it."""
        playing: ChunkReaders | None = self.playing
        if playing is not None and playing.clock.paused() and not playing.finished():
            playing.clock.release(perf_counter())
            for readers in (playing, self.ending):
                if readers is not None:
                    readers.wake()
            if self.loading is None:
                self._load()                # the chunk after it, which a show did not load
            return State.PLAYING
        place: int = self._place_shown(state) + (1 if state == State.PAUSED else 0)
        self._stop()
        self._load_from(min(place, self._timeline().total - 1))
        return State.SEEKING

    def _place_shown(self, state: State) -> int:
        """Camera 0's frame on the timeline shown last: while paused, the one asked for last."""
        if state in (State.SHOWING, State.PAUSED):
            with self.playback_lock:
                return self.paused_place
        shown: tuple[int, int] | None = self.hand_over.handed_over(0)
        if shown is None:
            with self.playback_lock:
                return self.paused_place
        return self._timeline().global_frame(*shown)

    def _stop(self) -> None:
        if self.back_buffer is not None:
            self.back_buffer.new_play()
        self.seek_outside = False
        self._set_play_chunk(-1)
        self.hand_over.start(None)
        self.known = self.playing or self.loading or self.known
        self._close_ending()
        for readers in (self.loading, self.playing):
            if readers is not None:
                readers.stop()
                self.closing.append(readers)
        self.loading = None
        self.playing = None

    def _clean(self) -> None:
        for readers in [r for r in self.closing if r.stopped()]:
            readers.join()
            self.closing.remove(readers)

    def _finished_loading(self) -> bool:
        """What is loading is ready to play, found at this pass (`_skip_unplayable`)."""
        return self.loading is None or self.loading.ready

    def _finished_playing(self) -> bool:
        return self.playing is None or self.playing.finished()

    def _finished_stopping(self) -> bool:
        return all(readers.stopped() for readers in self.closing)

    def _update_readouts(self) -> None:
        """On the player's thread: the panel's playback readouts, and the frames dropped since the last pass."""
        shown: tuple[int, int] | None = self.hand_over.handed_over(0)
        if shown is not None:
            self.update_gui(*shown)
        dropped: int = self.hand_over.take_dropped()
        self._drop_warning.add(dropped)
        self._drop_warning.warn(perf_counter())

    def _reset_readouts(self) -> None:
        """On the player's thread, at a stop: the playhead and the chunk back to 0; a pause keeps them."""
        self.settings.current_chunk = 0
        self.settings.playhead = [0.0, self._timeline().total / self.fps]

    # ── Getters and setters ───────────────────────────────────────────

    def _set_load_chunk(self, value: int) -> None:
        with self.playback_lock:
            self.load_chunk = value

    def _get_load_chunk(self) -> int:
        with self.playback_lock:
            return self.load_chunk

    def _set_play_chunk(self, value: int) -> None:
        with self.playback_lock:
            self.play_chunk = value

    def _get_play_chunk(self) -> int:
        with self.playback_lock:
            return self.play_chunk

    def _set_load_folder(self, value: str) -> None:
        with self.playback_lock:
            self.load_folder = value

    def _get_load_folder(self) -> str:
        with self.playback_lock:
            return self.load_folder

    def _timeline(self) -> Timeline:
        with self.playback_lock:
            return self.timeline

    # ── The app's side ────────────────────────────────────────────────

    def play(self, value: bool, name: str = '', prepare: bool = False) -> None:
        """``prepare``: probe the folder's chunk frame counts on the player thread before loading."""
        if value:
            if name not in self.folders:
                logger.warning(f"Folder {name} not found")
                return
            message: Message = Message(MessageType.START, name, prepare)
            self.active_folder = name
        else:
            message = Message(MessageType.STOP)
            self.active_folder = ''

        self.last_chunk = self.get_last_folder_chunk(name)
        self._send(message)

    def get_folder_names(self) -> list[str]:
        return list(self.folders.keys())

    def get_last_folder_chunk(self, folder: str) -> int:
        return self.folders[folder].last_chunk if folder in self.folders else 0

    def get_current_chunk(self) -> int:
        return self._get_play_chunk()

    def get_current_folder(self) -> str:
        return self._get_load_folder()

    def get_last_chunk(self) -> int:
        return self.last_chunk

    def get_drift(self) -> float:
        """How far apart the cameras' last frames gone out were captured, in ms."""
        return self.hand_over.drift

    def add_capture_callback(self, callback: CaptureCallback) -> None:
        if self.running:
            logger.warning('Player: cannot add callback while it is running')
            return
        self.hand_over.add_capture_callback(callback)

    def add_info_callback(self, callback: CaptureCallback) -> None:
        """Called with each camera's first capture of the player, once, before it goes out, on its reader's thread:
        its headers' info and its first lines."""
        if self.running:
            logger.warning('Player: cannot add callback while it is running')
            return
        self.hand_over.add_info_callback(callback)

    def add_loop_callback(self, callback: LoopCallback) -> None:
        """Called on the player thread when playback starts at the in marker: keep it short."""
        if self.running:
            logger.warning('Player: cannot add callback while it is running')
            return
        self._loop_callbacks.add_callback(callback)

    def add_jump_callback(self, callback: JumpCallback) -> None:
        """Called on the player thread when playback starts somewhere that does not follow what played: a seek,
        a scrub's frame, another folder; not a loop. What waits for the frames before it is to be dropped: keep it short."""
        if self.running:
            logger.warning('Player: cannot add callback while it is running')
            return
        self._jump_callbacks.add_callback(callback)

    # ── Settings callbacks ────────────────────────────────────────────

    def _on_start(self, _=None) -> None:
        folder: str = self.settings.folder
        if folder:
            self.play(True, folder)

    def _on_stop(self, _=None) -> None:
        self.play(False, '')

    def _on_folder_changed(self, folder: str) -> None:
        if folder and folder in self.folders:
            # prepare on the player thread: the probe runs ffprobe on every chunk and this callback
            # runs on the GUI event loop, which must not stall past the socket heartbeat
            self.play(True, folder, prepare=True)

    def _on_refresh_path(self, _=None) -> None:
        self.folders = RecordingFolder.find(Path(self.data_path) / self.settings.video_path)
        self.settings.available_folders = list(self.folders.keys())

    def _on_in_out(self, _=None) -> None:
        """The markers moved: playing, they take effect at once (`MessageType.MARKERS`); the file keeps them."""
        with self.playback_lock:
            before: Timeline = self.timeline
            self.timeline = Timeline.of(self.timeline.chunk_frames, self.settings.in_out)
            after: Timeline = self.timeline
        if self._loading_markers:
            return
        if self.active_folder:
            out_moved: bool = (before.end_chunk, before.end_offset) != (after.end_chunk, after.end_offset)
            self._send(Message(MessageType.MARKERS, frames=1 if out_moved else 0))
        if not self.settings.keep_markers:
            return
        folder: RecordingFolder | None = self.folders.get(self.settings.folder)
        if folder is not None:
            folder.write_markers(self.settings.in_out)

    def _on_scrub(self, value: float) -> None:
        """A marker dragged, or let go at -1. Without a recording playing there is nothing to pause."""
        if not self.active_folder:
            return
        if value < 0.0:
            self._send(Message(MessageType.RESUME))
            return
        with self.playback_lock:
            self.scrub_target = value
        self._send(Message(MessageType.SCRUB))

    def _on_seek(self, value: float) -> None:
        """The bar pressed, or back at -1. Without a recording playing there is nothing to move."""
        if value < 0.0 or not self.active_folder:
            return
        with self.playback_lock:
            self.seek_target = value
        self._send(Message(MessageType.SEEK))

    def _on_seek_frame(self, value: int) -> None:
        """Camera 0's frame to go to, or back at -1. Without a recording playing there is nothing to move."""
        if value < 0 or not self.active_folder:
            return
        self._send(Message(MessageType.SEEK, frames=value))

    def _on_pause(self, value: bool) -> None:
        self._send(Message(MessageType.PAUSE if value else MessageType.PLAY))

    def _on_step(self, _=None) -> None:
        if self.active_folder:
            self._send(Message(MessageType.STEP, frames=1))

    def _on_step_back(self, _=None) -> None:
        if self.active_folder:
            self._send(Message(MessageType.STEP, frames=-1))

    def update_gui(self, chunk: int, frame_id: int) -> None:
        """The panel's playhead and chunk at camera 0's frame shown, on the player's thread, at most 4 times a second:
        a settings write runs its share propagation and callbacks on the writing thread, never a reader's."""
        now: float = perf_counter()
        if now - self._gui_update_time < 0.25:
            return
        self._gui_update_time = now
        self.settings.current_chunk = chunk
        timeline: Timeline = self._timeline()
        self.settings.playhead = [timeline.global_frame(chunk, frame_id) / self.fps, timeline.total / self.fps]

    def _prepare_folder(self, name: str) -> None:
        """Probe every chunk's frame count, clear the faults, and take up the recording's markers; the caller starts
        playback."""
        folder: RecordingFolder | None = self.folders.get(name)
        chunk_frames: list[int] = folder.probe() if folder is not None else []
        with self._faults_lock:
            self._faults.clear()
            self._show_faults()
        with self.playback_lock:
            self.timeline = Timeline.of(chunk_frames, self.settings.in_out)
        self.settings.max_chunks = len(chunk_frames)
        self.settings.playhead = [0.0, sum(chunk_frames) / self.fps]
        if folder is None:
            return
        self._loading_markers = True
        try:
            self.settings.in_out = folder.read_markers() if self.settings.keep_markers else [0.0, 1.0]
        finally:
            self._loading_markers = False
        with self.playback_lock:
            self.timeline = Timeline.of(chunk_frames, self.settings.in_out)

    def set_fault(self, name: str, reason: str) -> None:
        """A fault of the play that `name` (a chunk, a replay) finds, with its reason for the panel; '' clears it. The
        health is amber while any is set; the finder logs it. From any thread."""
        with self._faults_lock:
            if reason:
                self._faults[name] = reason
            elif self._faults.pop(name, None) is None:
                return
            self._show_faults()

    def _show_faults(self) -> None:
        """The faults set as the health and its reason; under the faults' lock."""
        self.settings.health = Verdict.AMBER if self._faults else Verdict.GREEN
        self.settings.reason = '; '.join(self._faults[name] for name in sorted(self._faults))
