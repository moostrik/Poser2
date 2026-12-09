"""HD player: an hd_trio recording's cameras side by side in one OpenCV window, every track they hold drawn on them,
played by the recording player (`modules.recording`'s `Player`): each camera's frames at their recorded capture
times, decoded by ffmpeg on the CPU, or on the chip `--decoder` names when its trial decode passes there. A
recording is opened with the `open` button, which asks in a folder dialog, or from the command line; without one HD
player opens the last recording it opened, and where there is none its window holds only the `open` button. The
dialog starts in the last opened recording's version folder (`LastRecording`). Without a console, as built, it logs to
`hd_player.log` beside `last_recording.txt`.

    python -m apps.hd_trio.research.hd_player [RECORDING] [--height PIXELS] [--decoder CPU|iGPU|GPU]

The top row holds the `open` and `?` (help) buttons and a checkbox per track the recording holds, the first nine
numbered; an unchecked track is hidden and goes on being decoded. The bottom row holds the play/pause button, the
timeline, which seeks (click or drag it), and the previous and next frame buttons. The keys are `COMMANDS`, one per
command; the help shows them over the picture. The in and out markers are the recording player's (`in_out`), not
kept between runs: `o` puts the out marker after the frame shown, so that frame plays; a marker's bracket drags, the
picture following it, and dragged to the recording's end it is undone. Playback loops between the markers. The
window's close button quits.

The tracks HD player knows are drawn: `color` under everything, `segmentation_masks` tinted where `segmentation_boxes`
puts each tile, those boxes, `tracklets` (each box with its id), `players` (their box and slot) and `poses`. A line
track it does not know is written under its camera, its rows of the frame shown."""

import logging
import os
import sys
import time
from argparse import ArgumentParser
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from threading import Event, Lock
from typing import Any

import cv2
import numpy as np

from modules import camera
from modules.recording import Capture, ChunkFiles, Player, PlayerSettings, Row, TrackHeader, TrackKind, read_captures, \
    read_float, read_int
from modules.video import Hardware, decoder_works

from .provenance import commit

logger = logging.getLogger(__name__)

WINDOW: str = 'HD player'
CHUNK: int = 0                          # a converted recording's one chunk
MAX_CAMS: int = 8
JUMP_SECONDS: float = 1.0
BACK_BUFFER: float = 10.0               # s of the frames played last kept to step back to, within a quarter of the free memory
KEY_POLL: float = 0.01                  # s the window waits at most for a capture before it looks at the keys
DECODER: Hardware = Hardware.CPU        # each seek starts its decoders, which a chip takes 3 to 6 times as long to
                                        # do on HDgamma, and play is as light either way
TOP_HEIGHT: int = 34                    # px of the row of the button and the checkboxes
READOUT_HEIGHT: int = 26                # px of the time and frame readout
TIMELINE_HEIGHT: int = 24               # px of the timeline
TEXT_LINE: int = 16                     # px of a line of an unknown track's text
TEXT_LINES: int = 4                     # an unknown track's lines under a camera at most
MIN_SCORE: float = 0.3                  # a point scored lower is not drawn
MASK_OPACITY: float = 0.45
MASK_COLOR: tuple[int, int, int] = (60, 200, 60)        # BGR
BOX_COLOR: tuple[int, int, int] = (60, 200, 60)
TRACKLET_COLOR: tuple[int, int, int] = (170, 170, 170)
PLAYER_COLORS: tuple[tuple[int, int, int], ...] = ((255, 140, 40), (40, 120, 255), (200, 60, 220), (40, 220, 220))
POSE_COLOR: tuple[int, int, int] = (0, 220, 255)
TEXT_COLOR: tuple[int, int, int] = (235, 235, 235)
DIM_COLOR: tuple[int, int, int] = (140, 140, 140)
BAR_COLOR: tuple[int, int, int] = (40, 40, 40)
PLAYED_COLOR: tuple[int, int, int] = (90, 90, 90)
COLOR_TRACK: str = 'color'
MASKS_TRACK: str = 'segmentation_masks'
BOXES_TRACK: str = 'segmentation_boxes'
TRACKLETS_TRACK: str = 'tracklets'
PLAYERS_TRACK: str = 'players'
POSES_TRACK: str = 'poses'
KNOWN_TRACKS: frozenset[str] = frozenset({COLOR_TRACK, MASKS_TRACK, BOXES_TRACK, TRACKLETS_TRACK, PLAYERS_TRACK, POSES_TRACK})
BOX_COLUMNS: tuple[str, ...] = ('box_x_px', 'box_y_px', 'box_width_px', 'box_height_px')
SKELETON: tuple[tuple[str, str], ...] = (
    ('left_ankle', 'left_knee'), ('left_knee', 'left_hip'), ('right_ankle', 'right_knee'), ('right_knee', 'right_hip'),
    ('left_hip', 'right_hip'), ('left_shoulder', 'left_hip'), ('right_shoulder', 'right_hip'),
    ('left_shoulder', 'right_shoulder'), ('left_shoulder', 'left_elbow'), ('right_shoulder', 'right_elbow'),
    ('left_elbow', 'left_wrist'), ('right_elbow', 'right_wrist'), ('left_eye', 'right_eye'), ('nose', 'left_eye'),
    ('nose', 'right_eye'), ('left_eye', 'left_ear'), ('right_eye', 'right_ear'), ('left_ear', 'left_shoulder'),
    ('right_ear', 'right_shoulder'))
WINDOWS: bool = sys.platform == 'win32'
LEFT: int = 2424832 if WINDOWS else 81  # the arrows, as cv2.pollKey gives them; on Linux they share codes with capitals
RIGHT: int = 2555904 if WINDOWS else 83
UP: int = 2490368 if WINDOWS else 82
DOWN: int = 2621440 if WINDOWS else 84
NUMBERED_TRACKS: int = 9                # the tracks the keys 1 to 9 toggle, in their checkbox order
MARKER_COLOR: tuple[int, int, int] = (0, 200, 255)
MARKER_RANGE_COLOR: tuple[int, int, int] = (60, 80, 90)
HANDLE_REACH: int = 6                   # px around a marker's bracket that picks it up
HELP_OPACITY: float = 0.8
OPEN: str = 'open'                      # the buttons' control names; a checkbox's is its track's
HELP: str = '?'
PLAY_PAUSE: str = 'play/pause'
STEP_BACK: str = 'previous frame'
STEP: str = 'next frame'
BUTTON_WIDTH: int = 40                  # px of a transport button
APP_DATA: Path = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'HD player'
LAST_RECORDING: Path = APP_DATA / 'last_recording.txt'
LOG_FILE: Path = APP_DATA / 'hd_player.log'          # the log of the built HD player, which has no console


class Recording:
    """A converted recording as HD player plays it: its cameras, every track they hold, camera 0's capture times (the
    places of the timeline) and what its headers say of it."""

    def __init__(self, folder: Path) -> None:
        self.folder: Path = folder
        self.cam_ids: list[int] = []
        self.needs: list[TrackHeader] = []
        self.info: dict[str, Any] = {}
        self.timestamps: np.ndarray = np.zeros(0)
        for cam_id in range(MAX_CAMS):
            files: ChunkFiles = ChunkFiles(folder, cam_id, CHUNK)
            if not files.headers.is_file():
                continue
            captures = read_captures(files)
            if captures.info is None or not captures.lines:
                continue
            if not self.cam_ids:
                self.info = captures.info.info
                self.timestamps = np.array([line.timestamp for line in captures.lines])
            known: set[str] = {header.name for header in self.needs}
            self.needs += [header for header in captures.info.headers if header.name not in known]
            self.cam_ids.append(cam_id)
        if not self.cam_ids:
            raise RuntimeError(f'{folder} holds no recording of this layout')

    @property
    def tracks(self) -> list[str]:
        return [header.name for header in self.needs]

    @property
    def num_cams(self) -> int:
        return self.cam_ids[-1] + 1

    @property
    def places(self) -> int:
        return len(self.timestamps)

    @property
    def fps(self) -> float:
        """The first camera's frame rate, from its capture times."""
        return 1.0 / float(np.median(np.diff(self.timestamps))) if self.places > 1 else 30.0

    @property
    def estimated(self) -> bool:
        return bool(self.info.get('timing', {}).get('estimated', False))

    def color_file(self) -> Path:
        return ChunkFiles(self.folder, self.cam_ids[0], CHUNK).picture(COLOR_TRACK)

    def time(self, place: int) -> float:
        """The capture time of a place, s from the recording's first capture."""
        return float(self.timestamps[min(max(place, 0), self.places - 1)] - self.timestamps[0])

    def place_at(self, seconds: float) -> int:
        """The place nearest `seconds` from the first capture."""
        target: float = float(self.timestamps[0] + seconds)
        index: int = int(np.searchsorted(self.timestamps, target))
        if index <= 0:
            return 0
        if index >= self.places:
            return self.places - 1
        return index if self.timestamps[index] - target < target - self.timestamps[index - 1] else index - 1


def pick_decoder(asked: Hardware, path: Path) -> Hardware:
    """`asked` when it decodes `path` on this PC, else the CPU."""
    if decoder_works(asked, str(path)):
        return asked
    logger.warning('The %s does not decode %s here: decoding on the CPU', asked.value, path.name)
    return Hardware.CPU


# ── Drawing ───────────────────────────────────────────────────────────

def _box(row: Row, columns: tuple[str, ...], width: int, height: int) -> tuple[int, int, int, int] | None:
    """A row's box in `image` pixels, from its columns in fractions of the picture; None where one is missing."""
    x, y, w, h = (read_float(row.get(column)) for column in columns)
    if np.isnan([x, y, w, h]).any():
        return None
    return int(round(x * width)), int(round(y * height)), int(round(w * width)), int(round(h * height))


def draw_mask(image: np.ndarray, tiles: np.ndarray, rows: list[Row], tile_width: int, scale: float) -> None:
    """Each player's mask, its tile laid onto its crop's box (pixels of the recorded picture, drawn at `scale`) in
    `image`, tinted."""
    for row in rows:
        box: list[float] = [read_float(row.get(column)) for column in BOX_COLUMNS]
        if any(np.isnan(box)) or tile_width <= 0:
            continue
        tile: int = read_int(row['tile'])
        alpha: np.ndarray = tiles[:, tile * tile_width:(tile + 1) * tile_width]
        x, y, width, height = (int(round(value * scale)) for value in box)
        if width <= 0 or height <= 0 or alpha.size == 0:
            continue
        resized: np.ndarray = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + width, image.shape[1]), min(y + height, image.shape[0])
        if x0 >= x1 or y0 >= y1:
            continue
        weight: np.ndarray = resized[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) * (MASK_OPACITY / 255.0)
        region: np.ndarray = image[y0:y1, x0:x1]
        tint: np.ndarray = np.empty_like(region)
        tint[:] = MASK_COLOR
        image[y0:y1, x0:x1] = cv2.blendLinear(region, tint, 1.0 - weight, weight)


def draw_mask_boxes(image: np.ndarray, rows: list[Row], scale: float) -> None:
    """Each mask tile's crop box, in pixels of the recorded picture, drawn at `scale`."""
    for row in rows:
        box: list[float] = [read_float(row.get(column)) for column in BOX_COLUMNS]
        if any(np.isnan(box)):
            continue
        x, y, width, height = (int(round(value * scale)) for value in box)
        cv2.rectangle(image, (x, y), (x + width, y + height), BOX_COLOR, 1, cv2.LINE_AA)


def draw_tracklets(image: np.ndarray, rows: list[Row]) -> None:
    """Each tracklet's box and its id."""
    height, width = image.shape[:2]
    for row in rows:
        box = _box(row, camera.BOX_COLUMNS, width, height)
        if box is None:
            continue
        x, y, w, h = box
        cv2.rectangle(image, (x, y), (x + w, y + h), TRACKLET_COLOR, 1, cv2.LINE_AA)
        cv2.putText(image, f'tracklet {row.get("id", "")}', (x + 3, y + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    TRACKLET_COLOR, 1, cv2.LINE_AA)


def draw_players(image: np.ndarray, rows: list[Row]) -> None:
    """Each player's box, in its slot's color, with its slot and its tracklet's track_id."""
    height, width = image.shape[:2]
    for row in rows:
        box = _box(row, camera.BOX_COLUMNS, width, height)
        if box is None:
            continue
        x, y, w, h = box
        slot: int = read_int(row.get('slot', '0') or '0')
        color: tuple[int, int, int] = PLAYER_COLORS[slot % len(PLAYER_COLORS)]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
        cv2.putText(image, f'player {slot}  track {row.get("track_id", "")}', (x + 3, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_pose(image: np.ndarray, row: Row) -> None:
    """A pose's points and bones, its points recorded in its box."""
    height, width = image.shape[:2]
    bx, by, bw, bh = (read_float(row.get(column)) for column in ('box_x', 'box_y', 'box_width', 'box_height'))
    points: dict[str, tuple[int, int]] = {}
    for name in {joint for pair in SKELETON for joint in pair}:
        x, y, score = (read_float(row.get(f'{name}_{part}')) for part in ('x', 'y', 'score'))
        if np.isnan([x, y, score, bx, by, bw, bh]).any() or score < MIN_SCORE:
            continue
        points[name] = int((bx + x * bw) * width), int((by + y * bh) * height)
    thickness: int = max(2, width // 400)
    for a, b in SKELETON:
        if a in points and b in points:
            cv2.line(image, points[a], points[b], POSE_COLOR, thickness, cv2.LINE_AA)
    for point in points.values():
        cv2.circle(image, point, thickness + 2, POSE_COLOR, -1, cv2.LINE_AA)


def line_text(track: str, rows: list[Row]) -> list[str]:
    """An unknown line track's rows of a frame, a line each: its columns and values."""
    if not rows:
        return [f'{track}: -']
    return [f'{track}: ' + '  '.join(f'{column}={value}' for column, value in row.items()) for row in rows]


def _text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float, color: tuple[int, int, int] = TEXT_COLOR) -> int:
    """`text` put at `origin`; its width in pixels."""
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]


@dataclass(frozen=True)
class Control:
    """A drawn control: a button or a track's checkbox, and where it is in the window."""
    name: str
    x0: int
    y0: int
    x1: int
    y1: int

    def hit(self, x: int, y: int) -> bool:
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1


class Act(IntEnum):
    """What a key does."""
    PLAY_PAUSE = 0
    STEP_BACK = 1
    STEP = 2
    JUMP_BACK = 3
    JUMP = 4
    SET_IN = 5
    SET_OUT = 6
    GO_TO_IN = 7
    GO_TO_OUT = 8
    TRACK = 9
    HELP = 10


@dataclass(frozen=True)
class Command:
    """A key HD player answers: its codes as cv2.pollKey gives them, its name in the help and what it does."""
    act: Act
    codes: tuple[int, ...]
    key: str
    does: str


COMMANDS: tuple[Command, ...] = (
    Command(Act.PLAY_PAUSE, (ord(' '),), 'space', 'play, pause'),
    Command(Act.STEP_BACK, (LEFT,), 'left', 'one frame back'),
    Command(Act.STEP, (RIGHT,), 'right', 'one frame forward'),
    Command(Act.JUMP_BACK, (DOWN,), 'down', 'one second back'),
    Command(Act.JUMP, (UP,), 'up', 'one second forward'),
    Command(Act.SET_IN, (ord('i'),), 'i', 'in marker at this frame'),
    Command(Act.SET_OUT, (ord('o'),), 'o', 'out marker after this frame'),
    Command(Act.GO_TO_IN, (ord('I'),), 'shift+i', 'go to the in marker'),
    Command(Act.GO_TO_OUT, (ord('O'),), 'shift+o', 'go to the out marker'),
    Command(Act.TRACK, tuple(ord(str(n)) for n in range(1, NUMBERED_TRACKS + 1)), '1-9', 'show or hide the track of that number'),
    Command(Act.HELP, (ord('?'),), '?', 'show or hide this help'),
)
MOUSE_HELP: tuple[tuple[str, str], ...] = (
    ('open', 'open another recording'),
    ('a checkbox', 'show or hide its track'),
    ('the timeline', 'click or drag to go to a moment'),
    ('a marker', 'drag to move it; to the start or end to undo it'),
    ('close the window', 'quit'),
)


# ── The player ────────────────────────────────────────────────────────

class LastRecording:
    """The last recording HD player opened, kept in a small file in the user's own app data, so the open dialog starts
    beside it in the next run too. A file it cannot read or write, or a recording that is gone, is logged once."""

    def __init__(self, file: Path = LAST_RECORDING) -> None:
        self.file: Path = file
        self._told: bool = False

    def _tell(self, text: str, *args: Any) -> None:
        if not self._told:
            self._told = True
            logger.info(text, *args)

    def recording(self) -> Path | None:
        """The last recording's folder, which HD player opens at start; None where there is none or it is gone."""
        try:
            folder = Path(self.file.read_text(encoding='utf-8').strip())
        except (OSError, UnicodeDecodeError):
            return None
        if not folder.is_dir():
            logger.info('The last recording %s is gone: the open dialog asks for one', folder)
            return None
        return folder

    def start(self) -> Path | None:
        """The folder the open dialog starts in: the last recording's parent, its version folder; None where there is
        none, for the dialog's own start."""
        try:
            folder = Path(self.file.read_text(encoding='utf-8').strip())
        except FileNotFoundError:
            self._tell('No last recording in %s: the open dialog starts in its own folder', self.file)
            return None
        except (OSError, UnicodeDecodeError) as e:
            self._tell('The last recording in %s is not read (%s): the open dialog starts in its own folder', self.file, e)
            return None
        if not folder.parent.is_dir():
            self._tell("The last recording's folder %s is gone: the open dialog starts in its own folder", folder.parent)
            return None
        return folder.parent

    def remember(self, folder: Path) -> None:
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(str(folder.resolve()), encoding='utf-8')
        except OSError as e:
            self._tell('The last recording is not kept in %s: %s', self.file, e)


class HdPlayer:
    """The window and its loop around the recording player; see the module docstring. The player hands each camera's
    captures over on its readers' threads; the window shows the latest of each camera as they come."""

    def __init__(self, height: int, decoder: Hardware = DECODER, last: LastRecording | None = None) -> None:
        self.height: int = height
        self.last: LastRecording = last if last is not None else LastRecording()
        self.asked_decoder: Hardware = decoder
        self.decoder: Hardware = Hardware.CPU
        self.recording: Recording | None = None
        self.player: Player | None = None
        self.settings: PlayerSettings | None = None
        self.shown: dict[str, bool] = {}        # each track's checkbox
        self.place: int = 0                     # the first camera's frame shown last, or asked for since
        self.version: str = commit() or 'unknown'
        self._lock: Lock = Lock()
        self._captures: dict[int, Capture] = {}     # each camera's latest capture, by cam_id
        self._fresh: Event = Event()                # wakes the window: a capture came, or a checkbox changed
        self._changes: int = 0                      # captures and checkbox changes so far, under the lock
        self._drawn: int = -1                       # the changes the window shows
        self._first: Capture | None = None          # the first camera's capture the place was last taken from
        self._tiles: dict[int, tuple[Capture, np.ndarray, list[str]]] = {}     # each camera as drawn, and its capture
        self._controls: list[Control] = []
        self._timeline: tuple[int, int, int, int] = (0, 0, 0, 1)   # the timeline's top, bottom, left and right
        self._dragging: bool = False
        self._resume: bool = False              # a drag of the timeline plays on when let go
        self._open_asked: bool = False
        self.help: bool = False                     # the help shows over the picture
        self._handle: int = -1                      # the marker dragged: 0 in, 1 out, -1 none
        self._handle_place: int = 0                 # where the dragged marker is, as a frame
        self._window: bool = False                  # the window is made
        self._window_for: Recording | None = None
        self._image: np.ndarray | None = None

    @property
    def paused(self) -> bool:
        return self.settings is not None and self.settings.pause

    def open(self, folder: Path) -> bool:
        """Play the recording in `folder` from its start, in place of the one playing."""
        try:
            recording = Recording(folder)
        except (RuntimeError, OSError) as e:
            logger.error('%s', e)
            return False
        self.close()
        self.decoder = pick_decoder(self.asked_decoder, recording.color_file())
        settings = PlayerSettings()
        settings.video_path = ''
        settings.video_decoder = self.decoder
        settings.fps = recording.fps
        settings.back_buffer = True
        settings.back_buffer_length = BACK_BUFFER
        settings.keep_markers = False           # HD player keeps no markers between runs
        settings.initialize()
        settings.folder = folder.name
        player = Player(settings, recording.num_cams, recording.needs, str(folder.parent))
        player.add_capture_callback(self._on_capture)
        self.recording, self.settings, self.player = recording, settings, player
        self.last.remember(folder)
        self.shown = {track: self.shown.get(track, True) for track in recording.tracks}
        self.place = 0
        player.start()
        logger.info('Opened %s: cameras %s, %d frames, tracks %s, decoded on the %s', folder, recording.cam_ids,
                    recording.places, ', '.join(recording.tracks), self.decoder.value)
        return True

    def close(self) -> None:
        if self.player is not None:
            self.player.stop()
        self.player = self.settings = self.recording = None
        with self._lock:
            self._captures.clear()
        self._tiles.clear()
        self._first = None

    def _on_capture(self, capture: Capture) -> None:
        """On a reader's thread: a camera's capture, the latest of it."""
        with self._lock:
            self._captures[capture.cam_id] = capture
            self._changes += 1
        self._fresh.set()

    def _changed(self) -> None:
        """What the window shows changed apart from a capture: it is drawn again."""
        with self._lock:
            self._changes += 1
        self._fresh.set()

    # ── Transport ─────────────────────────────────────────────────────

    def toggle(self) -> None:
        if self.settings is not None:
            self.settings.pause = not self.settings.pause
            self._changed()

    def step(self, frames: int) -> None:
        if self.settings is not None:
            (PlayerSettings.step if frames > 0 else PlayerSettings.step_back).fire(self.settings)

    def seek(self, place: int) -> None:
        """Camera 0's frame `place`: shown, paused, or played on from."""
        if self.settings is None or self.recording is None:
            return
        self.place = min(max(place, 0), self.recording.places - 1)
        self.settings.seek_frame = self.place
        self.settings.seek_frame = -1
        self._changed()

    def jump(self, seconds: float) -> None:
        if self.recording is not None:
            self.seek(self.recording.place_at(self.recording.time(self.place) + seconds))

    def scrub(self, x: int) -> None:
        """The timeline dragged to `x`: the frame under it, shown paused."""
        if self.settings is None or self.recording is None:
            return
        self._show_place(self._place_at(x))

    def _place_at(self, x: int) -> int:
        """The frame under `x` on the timeline."""
        assert self.recording is not None
        _, _, left, right = self._timeline
        return min(max(int((x - left) * self.recording.places / max(right - left, 1)), 0), self.recording.places - 1)

    def _x_of(self, place: int) -> int:
        """Where frame `place` starts on the timeline, in the window."""
        assert self.recording is not None
        _, _, left, right = self._timeline
        return left + int(round(place / max(self.recording.places, 1) * (right - left)))

    def _show_place(self, place: int) -> None:
        """Frame `place`, shown paused while the timeline or a marker is dragged."""
        assert self.settings is not None and self.recording is not None
        self.place = min(max(place, 0), self.recording.places - 1)
        self.settings.scrub = (self.place + 0.25) / self.recording.places      # within the place: the player rounds
        self._changed()

    def _handle_at(self, x: int) -> int:
        """The set marker whose bracket is under `x`: 0 in, 1 out, -1 none."""
        if not self.markers_set():
            return -1
        first, end = self.markers()
        reach: list[tuple[int, int]] = [(abs(x - self._x_of(place)), handle) for handle, place in enumerate((first, end))]
        distance, handle = min(reach)
        return handle if distance <= HANDLE_REACH else -1

    def drag_handle(self, x: int) -> None:
        """The dragged marker to `x`; the picture shows its frame: the in marker's, or the last before the out."""
        assert self.recording is not None
        places: int = self.recording.places
        _, _, left, right = self._timeline
        if self._handle == 0:
            self._handle_place = 0 if x <= left + HANDLE_REACH else self._place_at(x)
            self._show_place(self._handle_place)
        else:
            self._handle_place = places if x >= right - HANDLE_REACH else self._place_at(x) + 1
            self._show_place(self._handle_place - 1)

    def drop_handle(self) -> None:
        """The dragged marker set where it was let go; at the recording's end it is undone."""
        assert self.settings is not None and self.recording is not None
        places: int = self.recording.places
        first, end = self.markers()
        if self._handle == 0:
            first = min(self._handle_place, end - 1)
        else:
            end = max(self._handle_place, first + 1)
        self.settings.in_out = [first / places, end / places]
        self._handle = -1

    def markers(self) -> tuple[int, int]:
        """The in marker's frame and the out marker's, the frame after the last one played; the recording's ends
        where none is set."""
        if self.settings is None or self.recording is None:
            return 0, 0
        places: int = self.recording.places
        a, b = sorted(self.settings.in_out)
        return round(a * places), max(round(b * places), round(a * places) + 1)

    def markers_set(self) -> bool:
        if self.recording is None:
            return False
        first, end = self.markers()
        return first > 0 or end < self.recording.places

    def set_in(self) -> None:
        """The in marker at the frame shown; an out marker before it goes."""
        if self.settings is None or self.recording is None:
            return
        _, end = self.markers()
        places: int = self.recording.places
        self.settings.in_out = [self.place / places, end / places if end > self.place else 1.0]
        self._changed()

    def set_out(self) -> None:
        """The out marker after the frame shown, so it plays; an in marker after it goes."""
        if self.settings is None or self.recording is None:
            return
        first, _ = self.markers()
        places: int = self.recording.places
        self.settings.in_out = [first / places if first <= self.place else 0.0, (self.place + 1) / places]
        self._changed()

    def go_to_in(self) -> None:
        self.seek(self.markers()[0])

    def go_to_out(self) -> None:
        """The last frame before the out marker."""
        self.seek(self.markers()[1] - 1)

    def toggle_track(self, number: int) -> None:
        """The track of checkbox `number`, from 1, shown or hidden."""
        if self.recording is not None and 1 <= number <= min(len(self.recording.tracks), NUMBERED_TRACKS):
            track: str = self.recording.tracks[number - 1]
            self.shown[track] = not self.shown.get(track, True)
            self._tiles.clear()
            self._changed()

    def toggle_help(self) -> None:
        self.help = not self.help
        self._changed()

    def key(self, key: int) -> None:
        """A key as cv2.pollKey gives it: what `COMMANDS` says it does; any other key does nothing."""
        command: Command | None = next((c for c in COMMANDS if key in c.codes), None)
        if command is None:
            return
        if command.act == Act.PLAY_PAUSE:
            self.toggle()
        elif command.act in (Act.STEP_BACK, Act.STEP):
            self.step(1 if command.act == Act.STEP else -1)
        elif command.act in (Act.JUMP_BACK, Act.JUMP):
            self.jump(JUMP_SECONDS if command.act == Act.JUMP else -JUMP_SECONDS)
        elif command.act == Act.SET_IN:
            self.set_in()
        elif command.act == Act.SET_OUT:
            self.set_out()
        elif command.act == Act.GO_TO_IN:
            self.go_to_in()
        elif command.act == Act.GO_TO_OUT:
            self.go_to_out()
        elif command.act == Act.TRACK:
            self.toggle_track(key - ord('0'))
        elif command.act == Act.HELP:
            self.toggle_help()

    def click(self, x: int, y: int) -> None:
        """A click on a control: a button pressed, or a checkbox toggled."""
        for control in self._controls:
            if control.hit(x, y):
                if control.name == OPEN:
                    self._open_asked = True
                elif control.name == HELP:
                    self.toggle_help()
                elif control.name == PLAY_PAUSE:
                    self.toggle()
                elif control.name in (STEP_BACK, STEP):
                    self.step(1 if control.name == STEP else -1)
                else:
                    self.shown[control.name] = not self.shown.get(control.name, True)
                    self._tiles.clear()
                    self._changed()
                return

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        top, bottom, left, right = self._timeline
        if event == cv2.EVENT_LBUTTONDOWN:
            if top <= y < bottom and left - HANDLE_REACH <= x < right + HANDLE_REACH and self.settings is not None:
                self._dragging = True
                self._resume = not self.settings.pause
                self.settings.pause = True
                self._handle = self._handle_at(x)
                if self._handle >= 0:
                    self.drag_handle(x)
                else:
                    self.scrub(x)
            else:
                self.click(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            if self._handle >= 0:
                self.drag_handle(x)
            else:
                self.scrub(x)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            if self.settings is not None:
                if self._handle >= 0:
                    self.drop_handle()
                    if self._resume:
                        self.settings.pause = False     # before the let go: playing, the player goes on from the in marker
                    self.settings.scrub = -1.0
                else:
                    self.settings.scrub = -1.0
                    if self._resume:
                        self.settings.pause = False
                self._changed()

    # ── The window ────────────────────────────────────────────────────

    def run(self) -> None:
        """The window until it is closed or quit; without a recording it holds only the `open` button."""
        while True:
            if not self._window or self._window_for is not self.recording:
                self._window = True
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(WINDOW, self._on_mouse)
                self._window_for = self.recording
                self._image = None
            self._fresh.wait(KEY_POLL)
            self._fresh.clear()             # before the count is read: a capture after it wakes the next wait
            with self._lock:
                changes: int = self._changes
            if changes != self._drawn or self._image is None:
                self._drawn = changes
                self._image = self.compose()
                cv2.imshow(WINDOW, self._image)
            key: int = cv2.pollKey()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key != -1:
                self.key(key)
            if self._open_asked:
                self._open_asked = False
                here: Path | None = self.recording.folder.parent if self.recording is not None else None
                folder: Path | None = ask_folder(self.last.start() or here)
                if folder is not None:
                    self.open(folder)
        self.close()
        cv2.destroyAllWindows()

    def compose(self) -> np.ndarray:
        """The top row, each camera's latest capture side by side with an unknown track's text under it, the readout
        and the bottom row; without a recording the top row over a line that asks for one."""
        if self.recording is None:
            width: int = 3 * self.height
            body: np.ndarray = np.zeros((self.height, width, 3), np.uint8)
            _text(body, f'No recording: press {OPEN}', (24, self.height // 2), 0.7, DIM_COLOR)
            return self._with_help(np.vstack((self._top_row(width), body)))
        with self._lock:
            captures: dict[int, Capture] = dict(self._captures)
        first: Capture | None = captures.get(self.recording.cam_ids[0])
        if first is not None and first is not self._first and not self._dragging:
            self._first = first
            self.place = first.source_frame.number
        pictures: list[np.ndarray] = []
        texts: list[list[str]] = []
        for cam_id in self.recording.cam_ids:
            capture: Capture | None = captures.get(cam_id)
            drawn = self._tiles.get(cam_id)
            if capture is not None and (drawn is None or drawn[0] is not capture):
                drawn = capture, *self.draw(capture)
                self._tiles[cam_id] = drawn
            pictures.append(drawn[1] if drawn is not None else np.zeros((self.height, self.height, 3), np.uint8))
            texts.append(drawn[2] if drawn is not None else [])
        height: int = max(picture.shape[0] for picture in pictures)
        strip: np.ndarray = np.hstack([cv2.copyMakeBorder(p, 0, height - p.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                                       for p in pictures])
        width: int = strip.shape[1]
        lines: int = min(max((len(t) for t in texts), default=0), TEXT_LINES)
        under: np.ndarray = np.zeros((lines * TEXT_LINE + (6 if lines else 0), width, 3), np.uint8)
        x: int = 0
        for picture, text in zip(pictures, texts):
            for i, line in enumerate(text[:lines]):
                _text(under, line[:picture.shape[1] // 7], (x + 6, (i + 1) * TEXT_LINE), 0.4, DIM_COLOR)
            x += picture.shape[1]
        top: np.ndarray = self._top_row(width)
        readout: np.ndarray = self._readout(width)
        bottom: np.ndarray = self._bottom_row(width, TOP_HEIGHT + strip.shape[0] + under.shape[0] + READOUT_HEIGHT)
        return self._with_help(np.vstack((top, strip, under, readout, bottom)))

    def _with_help(self, image: np.ndarray) -> np.ndarray:
        """`image` with the help over it under the top row, when it shows: each key of `COMMANDS`, then the mouse's."""
        if not self.help:
            return image
        lines: list[tuple[str, str]] = [(c.key, c.does) for c in COMMANDS] + [('', '')] + list(MOUSE_HELP)
        area: np.ndarray = image[TOP_HEIGHT:]
        shade: np.ndarray = area.copy()
        height: int = min(area.shape[0], 24 + len(lines) * 22)
        cv2.rectangle(shade, (0, 0), (min(area.shape[1], 560), height), (0, 0, 0), -1)
        cv2.addWeighted(shade, HELP_OPACITY, area, 1.0 - HELP_OPACITY, 0, dst=area)
        for i, (key, does) in enumerate(lines):
            y: int = 28 + i * 22
            if y > area.shape[0]:
                break
            _text(area, key, (16, y), 0.5)
            _text(area, does, (180, y), 0.5, DIM_COLOR if not key else TEXT_COLOR)
        return image

    def _top_row(self, width: int) -> np.ndarray:
        row: np.ndarray = np.full((TOP_HEIGHT, width, 3), BAR_COLOR, np.uint8)
        controls: list[Control] = [control for control in self._controls if control.y0 > 0]     # the bottom row's
        x: int = 8
        for name in (OPEN, HELP):
            label_width: int = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
            cv2.rectangle(row, (x, 6), (x + label_width + 16, TOP_HEIGHT - 6), TEXT_COLOR, 1)
            _text(row, name, (x + 8, TOP_HEIGHT - 12), 0.5)
            controls.append(Control(name, x, 0, x + label_width + 16, TOP_HEIGHT))
            x += label_width + 24
        x += 8
        for number, track in enumerate(self.recording.tracks if self.recording is not None else [], 1):
            box_top: int = (TOP_HEIGHT - 14) // 2
            cv2.rectangle(row, (x, box_top), (x + 14, box_top + 14), TEXT_COLOR, 1)
            if self.shown.get(track, True):
                cv2.rectangle(row, (x + 3, box_top + 3), (x + 11, box_top + 11), TEXT_COLOR, -1)
            numbered: str = f'{number} {track}' if number <= NUMBERED_TRACKS else track
            label: int = _text(row, numbered, (x + 20, box_top + 12), 0.45, TEXT_COLOR if self.shown.get(track, True) else DIM_COLOR)
            controls.append(Control(track, x, 0, x + 20 + label, TOP_HEIGHT))
            x += 34 + label
        version: str = f'HD player {self.version}'
        _text(row, version, (width - cv2.getTextSize(version, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] - 8, TOP_HEIGHT - 13),
              0.4, DIM_COLOR)
        self._controls = controls
        return row

    def _readout(self, width: int) -> np.ndarray:
        assert self.recording is not None
        row: np.ndarray = np.zeros((READOUT_HEIGHT, width, 3), np.uint8)
        timing: str = ' (estimated)' if self.recording.estimated else ''
        state: str = 'paused' if self.paused else 'playing'
        _text(row, f'{self.recording.folder.name}   frame {self.place} / {self.recording.places - 1}   '
                   f'{self.recording.time(self.place):8.3f} s{timing}   {state}   decoded on {self.decoder.value}',
              (8, 18), 0.5)
        keys: str = '? help'
        _text(row, keys, (width - cv2.getTextSize(keys, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] - 8, 18), 0.4, DIM_COLOR)
        return row

    def _bottom_row(self, width: int, top: int) -> np.ndarray:
        """The play/pause button, the timeline in the width left, and the previous and next frame buttons; `top`: the
        row's place in the window."""
        assert self.recording is not None
        row: np.ndarray = np.full((TIMELINE_HEIGHT, width, 3), BAR_COLOR, np.uint8)
        left, right = BUTTON_WIDTH, width - 2 * BUTTON_WIDTH
        buttons: list[tuple[str, int]] = [(PLAY_PAUSE, 0), (STEP_BACK, right), (STEP, right + BUTTON_WIDTH)]
        for name, x in buttons:
            _draw_button(row, name, x, self.paused)
        timeline: np.ndarray = row[:, left:right]
        span: int = right - left
        at: int = int(round(self.place / max(self.recording.places - 1, 1) * (span - 1)))
        self._timeline = (top, top + TIMELINE_HEIGHT, left, right)
        first, end = self.markers()
        if self._handle == 0:
            first = min(self._handle_place, end - 1)
        elif self._handle == 1:
            end = max(self._handle_place, first + 1)
        marked: bool = self._handle >= 0 or self.markers_set()
        x_in, x_out = self._x_of(first) - left, self._x_of(end) - left
        if marked:
            timeline[4:TIMELINE_HEIGHT - 4, x_in:x_out] = MARKER_RANGE_COLOR
        timeline[8:TIMELINE_HEIGHT - 8, :at + 1] = PLAYED_COLOR
        if marked:
            for x, way in ((x_in, 1), (min(x_out, span - 1), -1)):     # a bracket each: [ at in, ] at out
                cv2.line(timeline, (x, 1), (x, TIMELINE_HEIGHT - 2), MARKER_COLOR, 2)
                cv2.line(timeline, (x, 1), (x + way * 5, 1), MARKER_COLOR, 2)
                cv2.line(timeline, (x, TIMELINE_HEIGHT - 2), (x + way * 5, TIMELINE_HEIGHT - 2), MARKER_COLOR, 2)
        cv2.line(timeline, (at, 0), (at, TIMELINE_HEIGHT - 1), TEXT_COLOR, 2)
        self._controls = [control for control in self._controls if control.y0 == 0]     # the top row's
        self._controls += [Control(name, x, top, x + BUTTON_WIDTH, top + TIMELINE_HEIGHT) for name, x in buttons]
        return row

    def draw(self, capture: Capture) -> tuple[np.ndarray, list[str]]:
        """A camera's capture as shown, at the window's height: its color picture (black when hidden) with every
        shown track HD player knows drawn on it, and the text of the line tracks it does not know."""
        color = capture.pictures.get(COLOR_TRACK)
        source_height, source_width = color.image.shape[:2] if color is not None else (self.height, self.height)
        scale: float = self.height / source_height
        size: tuple[int, int] = (int(round(source_width * scale)), self.height)
        if color is not None and self.shown.get(COLOR_TRACK, True):
            image: np.ndarray = cv2.resize(color.image, size, interpolation=cv2.INTER_AREA)
        else:
            image = np.zeros((size[1], size[0], 3), np.uint8)
        rows = {name: sample.rows for name, sample in capture.lines.items()}
        masks = capture.pictures.get(MASKS_TRACK)
        if self.shown.get(MASKS_TRACK, True) and masks is not None and BOXES_TRACK in rows and MASKS_TRACK in capture.headers:
            tiles: np.ndarray = masks.image if masks.image.ndim == 2 else masks.image[..., 0]
            draw_mask(image, tiles, rows[BOXES_TRACK], int(capture.headers[MASKS_TRACK].info.get('tile_width', 0)), scale)
        if self.shown.get(BOXES_TRACK, True) and BOXES_TRACK in rows:
            draw_mask_boxes(image, rows[BOXES_TRACK], scale)
        if self.shown.get(TRACKLETS_TRACK, True) and TRACKLETS_TRACK in rows:
            draw_tracklets(image, rows[TRACKLETS_TRACK])
        if self.shown.get(PLAYERS_TRACK, True) and PLAYERS_TRACK in rows:
            draw_players(image, rows[PLAYERS_TRACK])
        if self.shown.get(POSES_TRACK, True) and POSES_TRACK in rows:
            for row in rows[POSES_TRACK]:
                draw_pose(image, row)
        cv2.putText(image, f'camera {capture.cam_id}  frame {capture.source_frame.number}', (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)
        text: list[str] = []
        for name, header in capture.headers.items():
            if name not in KNOWN_TRACKS and header.kind == TrackKind.LINE and self.shown.get(name, True):
                text += line_text(name, rows.get(name, []))
        return image, text


def _draw_button(row: np.ndarray, name: str, x: int, paused: bool) -> None:
    """A transport button's glyph in its `BUTTON_WIDTH` of the bottom row at `x`: play while paused, else pause; a
    step a bar and a triangle pointing its way."""
    middle: int = row.shape[0] // 2
    center: int = x + BUTTON_WIDTH // 2
    half: int = middle - 6
    cv2.rectangle(row, (x + 2, 2), (x + BUTTON_WIDTH - 3, row.shape[0] - 3), DIM_COLOR, 1)
    if name == PLAY_PAUSE and paused:
        triangle = np.array([(center - half // 2, middle - half), (center - half // 2, middle + half), (center + half, middle)])
        cv2.fillPoly(row, [triangle], TEXT_COLOR)
    elif name == PLAY_PAUSE:
        for bar in (center - 5, center + 2):
            cv2.rectangle(row, (bar, middle - half), (bar + 3, middle + half), TEXT_COLOR, -1)
    else:
        way: int = 1 if name == STEP else -1
        tip: int = center + way * half
        triangle = np.array([(center - way * half // 2, middle - half), (center - way * half // 2, middle + half), (tip, middle)])
        cv2.fillPoly(row, [triangle], TEXT_COLOR)
        cv2.rectangle(row, (min(tip, tip + way * 3), middle - half), (max(tip, tip + way * 3), middle + half), TEXT_COLOR, -1)


def ask_folder(start: Path | None = None) -> Path | None:
    """A recording's folder, chosen in a dialog; None when none was chosen."""
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    try:
        chosen: str = filedialog.askdirectory(title='Open a recording', initialdir=str(start) if start is not None else None)
    finally:
        root.destroy()
    return Path(chosen) if chosen else None


def main() -> None:
    parser = ArgumentParser(description='Plays an hd_trio recording with every track it holds.')
    parser.add_argument('recording', nargs='?', type=Path, help='a recording\'s folder; the last one opened when left out')
    parser.add_argument('--height', type=int, default=540, help='each camera\'s picture height on screen (px)')
    parser.add_argument('--decoder', choices=[h.name for h in Hardware if h != Hardware.AUTO],
                        default=DECODER.name, help='the chip the pictures are decoded on; the CPU where it cannot')
    args = parser.parse_args()
    log_format: str = '%(asctime)s %(levelname)s %(message)s'
    if sys.stderr is None:      # the built HD player has no console
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(level=logging.INFO, format=log_format, filename=LOG_FILE, filemode='w', encoding='utf-8')
    else:
        logging.basicConfig(level=logging.INFO, format=log_format)
    last = LastRecording()
    folder: Path | None = args.recording or last.recording()
    player = HdPlayer(args.height, Hardware[args.decoder], last)
    started: float = time.perf_counter()
    try:
        if folder is not None and player.open(folder):
            logger.info('Ready in %.2f s', time.perf_counter() - started)
        player.run()
    finally:
        player.close()


if __name__ == '__main__':
    main()
