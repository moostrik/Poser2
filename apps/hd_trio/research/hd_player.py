"""HD player: an hd_trio recording's cameras side by side in one OpenCV window, each with its players' poses and masks
drawn on it, played at the recorded capture times. Camera 0's frames are the places of the timeline; each other camera
shows its frame captured nearest to it. A recording is opened from the command line or through a folder dialog.

    python -m apps.hd_trio.research.hd_player [RECORDING] [--height PIXELS]

Keys: space plays and pauses, the left and right arrows (or `,` and `.`) step a frame, the up and down arrows (or `[` and
`]`) jump 10 s, `p` and `m` show the poses and the masks, `o` opens another recording, `q` or Esc quits. The slider
seeks.

It reads the recording's files through `modules.recording` and decodes its pictures with OpenCV, so it needs neither
the GPU nor a model."""

import logging
import threading
import time
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.recording import ChunkFiles, LineTrack, Row, TrackHeader, read_captures, read_float, read_int, read_line_track
from modules.utils import Waker

from .provenance import commit

logger = logging.getLogger(__name__)

WINDOW: str = 'HD player'
SLIDER: str = 'frame'
CHUNK: int = 0                          # a converted recording's one chunk
MAX_CAMS: int = 8
JUMP_SECONDS: float = 10.0
TICK_MS: int = 16                       # Windows' timer tick, rounded up
BAR_HEIGHT: int = 54                    # px of the readout above the pictures
MIN_SCORE: float = 0.3                  # a point scored lower is not drawn
MASK_OPACITY: float = 0.45
MASK_COLOR: tuple[int, int, int] = (60, 200, 60)        # BGR
POSE_COLOR: tuple[int, int, int] = (0, 220, 255)
TEXT_COLOR: tuple[int, int, int] = (235, 235, 235)
COLOR_TRACK: str = 'color'
POSES_TRACK: str = 'poses'
MASKS_TRACK: str = 'segmentation_masks'
BOXES_TRACK: str = 'segmentation_boxes'
BOX_COLUMNS: tuple[str, ...] = ('box_x_px', 'box_y_px', 'box_width_px', 'box_height_px')
SKELETON: tuple[tuple[str, str], ...] = (
    ('left_ankle', 'left_knee'), ('left_knee', 'left_hip'), ('right_ankle', 'right_knee'), ('right_knee', 'right_hip'),
    ('left_hip', 'right_hip'), ('left_shoulder', 'left_hip'), ('right_shoulder', 'right_hip'),
    ('left_shoulder', 'right_shoulder'), ('left_shoulder', 'left_elbow'), ('right_shoulder', 'right_elbow'),
    ('left_elbow', 'left_wrist'), ('right_elbow', 'right_wrist'), ('left_eye', 'right_eye'), ('nose', 'left_eye'),
    ('nose', 'right_eye'), ('left_eye', 'left_ear'), ('right_eye', 'right_ear'), ('left_ear', 'left_shoulder'),
    ('right_ear', 'right_shoulder'))
LEFT: tuple[int, ...] = (2424832, 81, ord(','))         # the keys, as cv2.waitKeyEx gives them on Windows and Linux
RIGHT: tuple[int, ...] = (2555904, 83, ord('.'))
UP: tuple[int, ...] = (2490368, 82, ord(']'))
DOWN: tuple[int, ...] = (2621440, 84, ord('['))


class Decoder:
    """One picture track's frames by number, decoded on its own thread: the asked frame and the LOOK_AHEAD after it.
    The thread reads on to a frame up to SKIP_LIMIT ahead and seeks to any other."""

    LOOK_AHEAD: int = 2
    SKIP_LIMIT: int = 60                    # frames; a seek decodes from the keyframe before, about as many

    def __init__(self, path: Path) -> None:
        self.capture: cv2.VideoCapture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f'{path.name} does not open')
        self.count: int = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next: int = 0                     # the frame the next read gives; the thread's only
        self._frames: dict[int, np.ndarray | None] = {}     # decoded frames by number; None where the read failed
        self._wanted: int = 0
        self._stopped: bool = False
        self._lock: threading.Lock = threading.Lock()
        self._decoded: threading.Event = threading.Event()
        self._waker: Waker = Waker()
        self._thread: threading.Thread = threading.Thread(target=self._run, name=f'decoder {path.name}', daemon=True)
        self._thread.start()

    def frame(self, number: int) -> np.ndarray | None:
        """Frame `number`, waited for when not decoded yet; None past the end or where it does not decode."""
        if not 0 <= number < self.count:
            return None
        while True:
            with self._lock:
                if number in self._frames:
                    if number != self._wanted:
                        self._wanted = number
                        self._waker.set()
                    return self._frames[number]
                self._wanted = number
                self._decoded.clear()
            self._waker.set()
            self._decoded.wait()

    def _run(self) -> None:
        while True:
            self._waker.wait(None)
            while True:
                with self._lock:
                    if self._stopped:
                        return
                    wanted: int = self._wanted
                    for number in [number for number in self._frames if not wanted <= number <= wanted + self.LOOK_AHEAD]:
                        del self._frames[number]
                    missing: list[int] = [number for number in range(wanted, min(wanted + self.LOOK_AHEAD + 1, self.count))
                                          if number not in self._frames]
                if not missing:
                    break
                image: np.ndarray | None = self._read(missing[0])
                with self._lock:
                    self._frames[missing[0]] = image
                    self._decoded.set()

    def _read(self, number: int) -> np.ndarray | None:
        try:
            if self._next < number <= self._next + self.SKIP_LIMIT:
                while self._next < number:
                    self.capture.grab()
                    self._next += 1
            elif number != self._next:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, number)
            ok, image = self.capture.read()
            self._next = number + 1
            return image if ok else None
        except Exception as e:                 # a thread goes on with the next item
            logger.error('Frame %d does not decode: %s', number, e)
            self._next = -self.SKIP_LIMIT - 1          # no frame is near: the next read seeks
            return None

    def release(self) -> None:
        with self._lock:
            self._stopped = True
        self._waker.set()
        self._thread.join()
        self._waker.close()
        self.capture.release()


@dataclass
class Camera:
    """One camera of a recording: its captures' times, its pictures and the lines it draws."""
    cam_id: int
    timestamps: np.ndarray
    color: Decoder
    masks: Decoder | None
    poses: LineTrack | None
    boxes: LineTrack | None
    tile_width: int

    def nearest(self, timestamp: float) -> int:
        """Its frame captured nearest to `timestamp`."""
        index: int = int(np.searchsorted(self.timestamps, timestamp))
        if index <= 0:
            return 0
        if index >= len(self.timestamps):
            return len(self.timestamps) - 1
        return index if self.timestamps[index] - timestamp < timestamp - self.timestamps[index - 1] else index - 1

    def release(self) -> None:
        self.color.release()
        if self.masks is not None:
            self.masks.release()


class Recording:
    """A recording's cameras, of one chunk each, and what its headers say of it."""

    def __init__(self, folder: Path) -> None:
        self.folder: Path = folder
        self.cameras: list[Camera] = []
        self.info: dict[str, Any] = {}
        for cam_id in range(MAX_CAMS):
            files: ChunkFiles = ChunkFiles(folder, cam_id, CHUNK)
            if not files.headers.is_file():
                continue
            captures = read_captures(files)
            if captures.info is None or not captures.lines:
                continue
            self.info = self.info or captures.info.info
            headers: dict[str, TrackHeader] = {header.name: header for header in captures.info.headers}
            masks_path: Path = files.picture(MASKS_TRACK)
            masks: Decoder | None = Decoder(masks_path) if MASKS_TRACK in headers and masks_path.is_file() else None
            self.cameras.append(Camera(cam_id, np.array([line.timestamp for line in captures.lines]), Decoder(files.picture(COLOR_TRACK)),
                                       masks, _line(files, headers, POSES_TRACK), _line(files, headers, BOXES_TRACK),
                                       int(headers[MASKS_TRACK].info.get('tile_width', 0)) if MASKS_TRACK in headers else 0))
        if not self.cameras:
            raise RuntimeError(f'{folder} holds no recording of this layout')

    @property
    def places(self) -> int:
        return len(self.cameras[0].timestamps)

    @property
    def estimated(self) -> bool:
        return bool(self.info.get('timing', {}).get('estimated', False))

    def time(self, place: int) -> float:
        """The capture time of a place, s from the recording's first capture."""
        return float(self.cameras[0].timestamps[place] - self.cameras[0].timestamps[0])

    def place_at(self, seconds: float) -> int:
        """The place nearest `seconds` from the first capture."""
        return self.cameras[0].nearest(self.cameras[0].timestamps[0] + seconds)

    def release(self) -> None:
        for camera in self.cameras:
            camera.release()


def _line(files: ChunkFiles, headers: dict[str, TrackHeader], name: str) -> LineTrack | None:
    return read_line_track(files, headers[name]) if name in headers else None


def draw_mask(image: np.ndarray, tiles: np.ndarray, rows: list[Row], tile_width: int) -> None:
    """Each player's mask, its tile laid back onto its crop's box in `image`, tinted."""
    for row in rows:
        box: list[float] = [read_float(row.get(column)) for column in BOX_COLUMNS]
        if any(np.isnan(box)) or tile_width <= 0:
            continue
        tile: int = read_int(row['tile'])
        alpha: np.ndarray = tiles[:, tile * tile_width:(tile + 1) * tile_width]
        x, y, width, height = (int(round(value)) for value in box)
        if width <= 0 or height <= 0:
            continue
        resized: np.ndarray = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + width, image.shape[1]), min(y + height, image.shape[0])
        if x0 >= x1 or y0 >= y1:
            continue
        weight: np.ndarray = resized[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) * (MASK_OPACITY / 255.0)
        region: np.ndarray = image[y0:y1, x0:x1]
        tint: np.ndarray = np.empty_like(region)
        tint[:] = MASK_COLOR
        image[y0:y1, x0:x1] = cv2.blendLinear(region, tint, 1.0 - weight, weight)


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


class HdPlayer:
    """The window and its loop; see the module docstring."""

    def __init__(self, height: int) -> None:
        self.height: int = height
        self.recording: Recording | None = None
        self.place: int = 0
        self.playing: bool = False
        self.poses: bool = True
        self.masks: bool = True
        self.version: str = commit() or 'unknown'
        self._play_origin: tuple[float, float] = (0.0, 0.0)      # (perf_counter, recording time) when play started
        self._slider_set: int = -1

    def open(self, folder: Path) -> bool:
        try:
            recording = Recording(folder)
        except (RuntimeError, OSError) as e:
            logger.error('%s', e)
            return False
        if self.recording is not None:
            self.recording.release()
        self.recording = recording
        self.place = 0
        self.playing = False
        cv2.destroyAllWindows()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar(SLIDER, WINDOW, 0, max(recording.places - 1, 1), self._on_slider)
        logger.info('Opened %s: %d cameras, %d frames', folder, len(recording.cameras), recording.places)
        return True

    def _on_slider(self, value: int) -> None:
        if value != self._slider_set:
            self.seek(value)

    def seek(self, place: int) -> None:
        assert self.recording is not None
        self.place = min(max(place, 0), self.recording.places - 1)
        self._play_origin = (time.perf_counter(), self.recording.time(self.place))

    def toggle(self) -> None:
        assert self.recording is not None
        self.playing = not self.playing
        self._play_origin = (time.perf_counter(), self.recording.time(self.place))

    def run(self) -> None:
        while self.recording is not None:
            key: int = -1
            if self.playing:
                # Each place is shown once, at its capture time: the next one, or the one due now when behind
                started, origin = self._play_origin
                due_now: int = self.recording.place_at(origin + time.perf_counter() - started)
                self.place = min(max(self.place + 1, due_now), self.recording.places - 1)
                if self.place == self.recording.places - 1:
                    self.playing = False
                image: np.ndarray = self.compose()
                due: float = started + self.recording.time(self.place) - origin
                # waitKeyEx ends on Windows' 15.6 ms tick: it takes the keys, a high-resolution sleep the rest
                wait: int = int((due - time.perf_counter()) * 1000) - TICK_MS
                if wait > 0:
                    key = cv2.waitKeyEx(wait)
                if key == -1 and due > time.perf_counter():
                    time.sleep(due - time.perf_counter())
                cv2.imshow(WINDOW, image)
            else:
                cv2.imshow(WINDOW, self.compose())
            self._slider_set = self.place
            cv2.setTrackbarPos(SLIDER, WINDOW, self.place)
            if key == -1:
                key = cv2.waitKeyEx(1 if self.playing else 30)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 or key in (ord('q'), 27):
                break
            self.key(key)
        if self.recording is not None:
            self.recording.release()
        cv2.destroyAllWindows()

    def key(self, key: int) -> None:
        assert self.recording is not None
        if key == ord(' '):
            self.toggle()
        elif key in LEFT:
            self.playing = False
            self.seek(self.place - 1)
        elif key in RIGHT:
            self.playing = False
            self.seek(self.place + 1)
        elif key in UP:
            self.seek(self.recording.place_at(self.recording.time(self.place) + JUMP_SECONDS))
        elif key in DOWN:
            self.seek(self.recording.place_at(self.recording.time(self.place) - JUMP_SECONDS))
        elif key == ord('p'):
            self.poses = not self.poses
        elif key == ord('m'):
            self.masks = not self.masks
        elif key == ord('o'):
            folder: Path | None = ask_folder(self.recording.folder.parent)
            if folder is not None:
                self.open(folder)

    def compose(self) -> np.ndarray:
        """The cameras' pictures at the place, side by side, under the readout."""
        assert self.recording is not None
        moment: float = float(self.recording.cameras[0].timestamps[self.place])
        pictures: list[np.ndarray] = []
        for camera in self.recording.cameras:
            frame: int = self.place if camera.cam_id == self.recording.cameras[0].cam_id else camera.nearest(moment)
            image: np.ndarray | None = camera.color.frame(frame)
            image = np.zeros((self.height, self.height, 3), np.uint8) if image is None else image.copy()
            if self.masks and camera.masks is not None and camera.boxes is not None:
                tiles: np.ndarray | None = camera.masks.frame(frame)
                if tiles is not None:
                    draw_mask(image, tiles[..., 0], camera.boxes.rows(frame), camera.tile_width)
            if self.poses and camera.poses is not None:
                for row in camera.poses.rows(frame):
                    draw_pose(image, row)
            scale: float = self.height / image.shape[0]
            image = cv2.resize(image, (int(round(image.shape[1] * scale)), self.height), interpolation=cv2.INTER_AREA)
            cv2.putText(image, f'camera {camera.cam_id}  frame {frame}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        TEXT_COLOR, 1, cv2.LINE_AA)
            pictures.append(image)
        strip: np.ndarray = np.hstack(pictures)
        bar: np.ndarray = np.zeros((BAR_HEIGHT, strip.shape[1], 3), np.uint8)
        seconds: float = self.recording.time(self.place)
        timing: str = ' (estimated)' if self.recording.estimated else ''
        state: str = 'playing' if self.playing else 'paused'
        cv2.putText(bar, f'{self.recording.folder.name}   frame {self.place} / {self.recording.places - 1}   '
                    f'{seconds:8.3f} s{timing}   {state}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 1, cv2.LINE_AA)
        cv2.putText(bar, f'space play/pause   <- -> frame   up/down 10 s   p poses   m masks   o open   q quit   '
                    f'HD player {self.version}', (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1, cv2.LINE_AA)
        return np.vstack((bar, strip))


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
    parser = ArgumentParser(description='Plays an hd_trio recording with its poses and masks.')
    parser.add_argument('recording', nargs='?', type=Path, help='a recording\'s folder; a dialog asks when left out')
    parser.add_argument('--height', type=int, default=540, help='each camera\'s picture height on screen (px)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    folder: Path | None = args.recording or ask_folder()
    if folder is None:
        return
    player = HdPlayer(args.height)
    if player.open(folder):
        player.run()


if __name__ == '__main__':
    main()
