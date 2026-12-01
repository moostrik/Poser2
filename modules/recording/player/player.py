"""Plays a folder of camera recordings: every camera's chunks in step on one clock, the recorded time
(`PlayClock`), each frame handed over at its recorded capture, a frame's tracks
together (`FrameHandOver`), between in and out markers on the timeline, and the panel's playback
readouts. It feeds a source (the oak `Camera` with clips, or the replay camera). A chunk is one `.mkv` with color,
depth and its confidence when they were recorded, and metadata (`chunk`), or a color-only clip of before. The app
declares the tracks it plays (`expected_tracks`), and the tracks a folder holds are read from its chunks when it opens
and shown on the panel (`held_tracks`); a chunk plays the expected tracks it holds. A chunk's readers are
`ChunkReaders`; the folders, their markers and the timeline are `RecordingFolder` and `Timeline`.

Each folder keeps its own markers (`RecordingFolder`). Dragging one pauses playback and shows the frame under it, the newest one
asked for as fast as a frame can be fetched; letting go plays from the in marker. Pressing the bar
beside them moves only the playhead: playback goes on from there, and a place outside the markers
shows its frame and plays from the in marker."""

import logging
from dataclasses import dataclass
from threading import Thread, Event, Lock
from pathlib import Path
from typing import Callable, TypeAlias
from enum import Enum, auto
from queue import Queue, Empty
from time import perf_counter

from modules.camera import ClipFrameCallback, ClipInfo, ClipInfoCallback
from modules.settings import BaseSettings, Field, Widget
from modules.utils import Broadcast, DropWarning, Waker
from modules.video import Hardware

from ..chunk import IMAGE_TRACKS, ChunkInfo, FrameMetadata, Track, Container, chunk_tracks
from .chunk_readers import ChunkReaders, Decoding
from .recording_folder import FolderProbe, RecordingFolder, Timeline, locate
from .frame_hand_over import FrameHandOver

logger = logging.getLogger(__name__)


class PlayerSettings(BaseSettings):

    # ── Initial settings ───────────────────────────────────────────────
    num_cams:           Field[int]              = Field(1, access=Field.INIT, description="Number of cameras")
    fps:                Field[float]            = Field(30.0, min=1.0, max=120.0, access=Field.INIT, description="Frame rate of the playhead and of untimed clips (fps)")
    video_path:         Field[str]              = Field("recordings", access=Field.INIT, description="Video recordings directory")
    video_decoder:      Field[Hardware]         = Field(Hardware.iGPU, access=Field.INIT, description="The chip the video is decoded on")
    expected_tracks:    Field[list[Track]]      = Field([Track.VIDEO], access=Field.INIT, visible=False, saved=False, description="The tracks the app plays, declared by the app")

    # ── Playback controls ─────────────────────────────────────────────
    start:              Field[bool]             = Field(False, widget=Widget.button, description="Start playback", newline=True)
    stop:               Field[bool]             = Field(False, widget=Widget.button, description="Stop playback")
    available_folders:  Field[list[str]]        = Field([""], access=Field.READ, visible=False, description="Available recording folders")
    held_tracks:        Field[list[Track]]      = Field([Track.VIDEO], access=Field.READ, widget=Widget.checklist, label="Tracks", saved=False, description="The tracks the recording holds")
    folder:             Field[str]              = Field("", widget=Widget.text_select, options=available_folders, description="Recording folder")
    refresh:            Field[bool]             = Field(False, widget=Widget.button, description="Refresh recording folders")
    playhead:           Field[list[float]]      = Field([0.0, 0.0], access=Field.READ, visible=False, description="Playhead and length of the recording (s)")
    scrub:              Field[float]            = Field(-1.0, visible=False, saved=False, description="Where the dragged marker is, as a fraction of the length; -1 when none is")
    seek:               Field[float]            = Field(-1.0, visible=False, saved=False, description="Where the bar was pressed, as a fraction of the length; -1 otherwise")
    in_out:             Field[list[float]]      = Field([0.0, 1.0], widget=Widget.timeline, options=playhead, drag=scrub, seek=seek, saved=False, label="In / Out", newline=True,
                                                        description="In and out markers, fractions of the length (0-1); kept per recording", access=Field.READWRITE)
    current_chunk:      Field[int]              = Field(0, access=Field.READ, description="Current chunk", newline=True)
    max_chunks:         Field[int]              = Field(0, access=Field.READ, description="Total chunks")


PASS: float = 0.01      # s the player's thread waits at most between passes: it looks whether its readers loaded or ended

# Playback (re)starting at the in marker: the first play of a folder and every loop, not a scrub.
LoopCallback: TypeAlias = Callable[[], None]
# Playback starting somewhere that does not follow what played.
JumpCallback: TypeAlias = Callable[[], None]


class State(Enum):
    IDLE = auto()
    LOAD = auto()
    LOADING = auto()
    PLAYING = auto()
    STOP = auto()
    STOPPING = auto()
    SCRUB = auto()
    SEEKING = auto()

class MessageType(Enum):
    START = auto()
    STOP = auto()
    SCRUB = auto()
    RESUME = auto()
    SEEK = auto()

@dataclass(frozen=True)
class Message:
    """A message to the player's thread: its kind, the folder for a start, and whether to probe that folder first."""
    kind: MessageType
    value: str = ''
    prepare: bool = False


class Player(Thread):
    def __init__(self, settings: PlayerSettings, data_path: str = "", gray: bool = False, nv12: bool = False) -> None:
        """``gray``: the consuming pipeline is mono, so video decodes straight to gray. ``nv12``: color decodes to
        packed NV12, as a camera delivers it to an uploader that converts on the GPU (and half the bytes of BGR)."""
        super().__init__()
        self.settings: PlayerSettings = settings
        self.data_path: str = data_path
        self.gray: bool = gray
        self.nv12: bool = nv12 and not gray
        self.num_cams: int = settings.num_cams
        self.tracks: list[Track] = settings.expected_tracks     # the tracks it plays, those a chunk holds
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
        self.last_chunk: int = 0             # the last chunk's number of the folder asked to play
        self.timeline: Timeline = Timeline()
        self.load_folder: str = ''
        self.held: list[Track] = []         # the tracks the folder probed last holds
        self.active_folder: str = ''        # folder we currently intend to play ('' = stopped)
        self._loading_markers: bool = False   # a load writes `in_out`: not a move to save
        self.suffix: str = Container.MP4.value       # a color-only chunk is an mp4, whatever its codec

        self.folders: dict[str, RecordingFolder] = RecordingFolder.find(Path(data_path) / settings.video_path)
        self.settings.available_folders = list(self.folders.keys())
        self.settings.held_tracks = []

        self.decoder: Hardware = settings.video_decoder

        self.loading: ChunkReaders | None = None        # the readers of the chunk being loaded,
        self.playing: ChunkReaders | None = None        # of the one playing,
        self.ending: ChunkReaders | None = None         # of the one before it, its last frames while the next plays,
        self.closing: list[ChunkReaders] = []           # and of those stopped, until their threads end
        self._skipped: set[int] = set()                 # the chunks skipped since one last played
        self.known: ChunkReaders | None = None          # the last chunk played: its metadata for a seek after a stop
        self.hand_over: FrameHandOver = FrameHandOver(list(IMAGE_TRACKS))
        self._drop_warning: DropWarning = DropWarning("Player frames")    # the hand-over's drops, warned of as a stage's

        self.playback_lock: Lock = Lock()
        self._loop_callbacks: Broadcast[[]] = Broadcast(name='Player loop')
        self._jump_callbacks: Broadcast[[]] = Broadcast(name='Player jump')
        self._info_callbacks: Broadcast[[ClipInfo]] = Broadcast(name='Player info')
        self._info_handed: bool = False     # the clip info goes out once, before the first chunk plays
        self._gui_update_time: float = 0.0

        # Bind player settings callbacks
        self.settings.bind(PlayerSettings.start, self._on_start)
        self.settings.bind(PlayerSettings.stop, self._on_stop)
        self.settings.bind(PlayerSettings.folder, self._on_folder_changed)
        self.settings.bind(PlayerSettings.in_out, self._on_in_out)
        self.settings.bind(PlayerSettings.scrub, self._on_scrub)
        self.settings.bind(PlayerSettings.seek, self._on_seek)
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
        self.settings.unbind(PlayerSettings.refresh, self._on_refresh_path)
        self._waker.close()

    def _send(self, message: Message) -> None:
        """A message to the player's thread, which it wakes."""
        self.state_messages.put(message)
        self._waker.set()

    def run(self) -> None:
        state: State = State.IDLE
        self.running = True

        # Auto-start if a folder was loaded from settings file
        folder = self.settings.folder
        if folder and folder in self.folders:
            self.play(True, folder, prepare=True)
        elif folder:
            logger.warning(f"The player's folder '{folder}' is not in {self.data_path}/{self.settings.video_path}: nothing plays until one is picked")
        else:
            logger.warning("The player's folder is not set in the settings file: nothing plays until one is picked")

        while self.running:
            try:
                message: Message | None = None
                try:
                    message = self.state_messages.get(block=False)
                except Empty:
                    message = None

                if message and message.kind == MessageType.START:
                    if message.prepare:
                        self._prepare_folder(message.value)
                    self.hand_over.take_dropped()
                    self.settings.held_tracks = self.held
                    self._skipped.clear()
                    self._set_load_folder(message.value)
                    self._set_load_chunk(-1)
                    self._set_play_chunk(-1)
                    state = State.LOAD
                if message and message.kind == MessageType.STOP:
                    state = State.STOP
                if message and message.kind == MessageType.SCRUB and state in (State.LOAD, State.LOADING, State.PLAYING):
                    self._stop()
                    self.scrub_shown = -1.0
                    state = State.SCRUB
                if message and message.kind == MessageType.RESUME and state == State.SCRUB:
                    self._set_load_chunk(-1)
                    self._set_play_chunk(-1)
                    state = State.LOAD
                if message and message.kind == MessageType.SEEK and state in (State.LOAD, State.LOADING, State.PLAYING, State.SEEKING):
                    self._stop()
                    self._load_seek()
                    state = State.SEEKING
                state = self._skip_unplayable(state)
                if state == State.SEEKING and self._finished_loading():
                    self._start(loop=False)
                    if self.seek_outside:
                        self._set_load_chunk(self._timeline().start_chunk - 1)      # so the next load is the in marker's
                    self._load()
                    state = State.PLAYING
                if state == State.SCRUB:
                    self._update_scrub()
                if state == State.LOAD:
                    self._stop()
                    self._load()
                    state = State.LOADING
                if state == State.LOADING and self._finished_loading():
                    self._start()
                    self._load()
                    state = State.PLAYING
                if state == State.PLAYING and self._follows() and self._finished_loading():
                    self._follow()
                if state == State.PLAYING and self._finished_playing() and self._finished_loading():
                    self._start(follows=not self.seek_outside)
                    self.seek_outside = False
                    self._load()
                if self._retire() and state == State.PLAYING:
                    self._load()
                if state == State.STOP:
                    self._stop()
                    self._reset_readouts()
                    state = State.STOPPING
                if state == State.STOPPING and self._finished_stopping():
                    state = State.IDLE
                self._clean()
                self._update_readouts()

                if self.stop_event.is_set() and state == State.IDLE:
                    self.running = False
            except Exception:
                logger.exception("Player error")

            self._waker.wait(perf_counter() + PASS)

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
        decoding = Decoding(self.gray, self.nv12, self.decoder, self.fps, self.suffix)
        self.loading = ChunkReaders(self.folders[self.load_folder], self._get_load_chunk(), lo, hi, self.num_cams, self.tracks,
                                    self.hand_over.submit_frame, decoding, known)

    def _skip_unplayable(self, state: State) -> State:
        """What was loaded without any color is skipped: the markers' next chunk loads, or the player stops when none
        of them can play; a scrub shows nothing of it. The state after it."""
        readers: ChunkReaders | None = self.loading
        if readers is None or not readers.loaded():
            return state
        if readers.ready or readers.make_ready():
            return state
        logger.error('Chunk %d of %s is skipped: no color to play', readers.chunk, readers.folder.name)
        readers.stop()
        self.closing.append(readers)
        self.loading = None
        if state == State.SCRUB:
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

    def _start(self, loop: bool = True, follows: bool = False) -> None:
        """Play what is loaded. ``loop``: the loop callbacks may hear of it, at the in marker. ``follows``: it is
        what comes after the one that played, the next chunk or the loop's first: its clock carries the playing one's on,
        and no jump is told."""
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
        self.hand_over.start(readers)

        if not runs_on and not loops:
            self._jump_callbacks()

        if readers is not None:
            self._hand_info(readers)
            if runs_on:
                assert before is not None
                readers.clock.carry_on(before.clock, perf_counter())
            elif loops:
                assert before is not None
                readers.clock.loop_on(before.clock, before.period, perf_counter())
            else:
                readers.clock.start(perf_counter())     # last: a frame is due at its capture, the first one now
            readers.play()

        if readers is not None and readers.chunk == self._timeline().start_chunk and loop:
            self._loop_callbacks()

    def _hand_info(self, readers: ChunkReaders) -> None:
        """Each camera's clip info, from the first chunk played, before its first frame; once a run."""
        if self._info_handed:
            return
        self._info_handed = True
        for c in range(self.num_cams):
            info: ChunkInfo | None = readers.info(c)
            first: FrameMetadata | None = readers.frame(c, readers.first.get(c, 0))
            self._info_callbacks(ClipInfo(c, info.straightened if info is not None else None,
                                          first.readings if first is not None else None,
                                          (info.width, info.height) if info is not None else None,
                                          info.intrinsics if info is not None else None,
                                          info.mirror if info is not None else False,
                                          info.depth if info is not None else False,
                                          info.depth_alignment if info is not None else None))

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

    def _load_seek(self) -> None:
        """The readers from the pressed place on, up to the out marker. Outside the markers there is
        only that frame to play."""
        with self.playback_lock:
            target: float = self.seek_target
        timeline: Timeline = self._timeline()
        if timeline.total <= 0:
            return
        place: int = timeline.place(target)
        chunk, frame = locate(timeline.chunk_frames, place)
        self.seek_outside = not timeline.within_markers(place)
        self._set_load_chunk(chunk)
        if self.seek_outside:
            self._load_chunk(frame, frame + 1)
        else:
            self._load_chunk(frame, timeline.end_offset if chunk == timeline.end_chunk else None)

    def _stop(self) -> None:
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
        """On the player's thread, at a stop: the playhead and the chunk back to 0, no track held; a pause keeps them."""
        self.settings.held_tracks = []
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

    def plays(self, cam_id: int, track: Track) -> bool:
        """Whether a camera's frames play `track`: the app expects it, and the chunk they play from holds it."""
        return track in self.tracks and track in chunk_tracks(self.hand_over.info(cam_id))

    def get_chunk_info(self, cam_id: int) -> ChunkInfo | None:
        """The fixed info of the chunk a camera's frames play from; None for a recording without it."""
        return self.hand_over.info(cam_id)

    def add_frame_callback(self, callback: ClipFrameCallback) -> None:
        if self.running:
            logger.warning('Player: cannot add callback while it is running')
            return
        self.hand_over.add_frame_callback(callback)

    def add_info_callback(self, callback: ClipInfoCallback) -> None:
        """Called on the player thread with each camera's clip info, once, before the first frame goes out."""
        if self.running:
            logger.warning('Player: cannot add callback while it is running')
            return
        self._info_callbacks.add_callback(callback)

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
            # prepare on the player thread: the probe decodes whole clips and this callback
            # runs on the GUI event loop, which must not stall past the socket heartbeat
            self.play(True, folder, prepare=True)

    def _on_refresh_path(self, _=None) -> None:
        self.folders = RecordingFolder.find(Path(self.data_path) / self.settings.video_path)
        self.settings.available_folders = list(self.folders.keys())

    def _on_in_out(self, _=None) -> None:
        with self.playback_lock:
            self.timeline = Timeline.of(self.timeline.chunk_frames, self.settings.in_out)
        if self._loading_markers:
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
        """Probe every chunk's frame count and the tracks the recording holds, and take up its markers; the caller
        starts playback."""
        folder: RecordingFolder | None = self.folders.get(name)
        probed: FolderProbe = folder.probe(self.suffix) if folder is not None else FolderProbe([], {Track.VIDEO})
        chunk_frames: list[int] = probed.chunk_frames
        self.held = sorted(probed.tracks)
        missing: list[str] = [track.name for track in self.tracks if track not in probed.tracks]
        if missing:
            logger.warning("%s holds no %s track", name, ', '.join(missing))
        with self.playback_lock:
            self.timeline = Timeline.of(chunk_frames, self.settings.in_out)
        self.settings.max_chunks = len(chunk_frames)
        self.settings.playhead = [0.0, sum(chunk_frames) / self.fps]
        if folder is None:
            return
        self._loading_markers = True
        try:
            self.settings.in_out = folder.read_markers()
        finally:
            self._loading_markers = False
        with self.playback_lock:
            self.timeline = Timeline.of(chunk_frames, self.settings.in_out)
