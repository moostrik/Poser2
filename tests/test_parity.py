"""Guard test for the rules the camera's pipeline and the PC's both run, each its own copy: the same players and boxes go
through both, and any difference fails. The camera's side runs from the crop Script's source, as the device runs it;
the PC's through its player selector, crop step and pose box. Their default values are held equal too, and the selection's two
copies' functions. Needs depthai 3 (`.venv`), where the camera pipeline is built, but for the copies; skipped
elsewhere."""

import ast
import random
import struct
import unittest
from collections import defaultdict
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from modules.utils import Rect

DEPTHAI_3: bool = version('depthai').startswith('3.')
ROOT: Path = Path(__file__).resolve().parents[1]
SELECTOR_COPIES: tuple[str, str] = ('modules/camera/oak4/stages/player_selection.py', 'modules/perception/player_selection.py')

if DEPTHAI_3:
    import depthai as dai

    from modules.camera import CameraTracklet, CameraTracklets, TrackingStatus, TrackletDict
    from modules.camera.oak4 import CameraPersonDetectorSettings, CameraPoseCropSettings
    from modules.camera.oak4.stages.pose_crop import CROP_FORMAT, CROPS, FRAMES, LAST_POSES, LOST_TIME, SETTINGS, TRACKLETS, \
        crop_script, pack_settings
    from modules.perception import CropStep, PersonDetectorSettings, PlayerSelector, PlayerSelectorSettings, PoseDetectorSettings
    from modules.pose import pose_box
    from modules.tracker import LOST_TIME as OC_SORT_LOST_TIME

FRAME: tuple[int, int] = (992, 800)
CROP: tuple[int, int] = (288, 384)
STEP: float = 1.0 / 32.0                # s between two frames: exact in binary, so a timeout's boundary is met exactly
EXACT_GATES: tuple[float, ...] = (0.0625, 0.25, 0.5, 0.25, 0.375, 0.25)     # gates a box on a 1/64 grid meets exactly

type Track = tuple[int, str, int, float, float, float, float]   # device id, status, age, x, y, width, height
type Step = tuple[float, list[Track]]                           # a frame's time and its tracker's message
type Players = list[tuple[int, int]]                            # a frame's players: (slot, device id)


def camera_scope() -> dict:
    """What the crop Script defines before its loop, run as the device runs it."""
    source: str = crop_script(*CROP, dai.ImgFrame.Type.BGR888i, 0, 1)
    scope: dict = {}
    exec(source[:source.index('try:')], scope)
    return scope


def functions(path: Path) -> dict[str, str]:
    """The source of each top-level function of the file at `path`, by its name."""
    source: str = path.read_text(encoding='utf-8')
    return {node.name: ast.get_source_segment(source, node) or '' for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef)}


class FakeInput:
    """A Script's input with messages waiting; a `get` without one ends the Script's loop."""

    def __init__(self) -> None:
        self.waiting: list = []

    def get(self):
        return self.waiting.pop(0)

    def tryGet(self):
        return self.waiting.pop(0) if self.waiting else None


def settings_with(gates: tuple[float, ...] | None, timeout: float | None) -> 'CameraPoseCropSettings':
    """The camera's pose crop settings with these gates and stay timeout; the defaults where None."""
    settings = CameraPoseCropSettings()
    if gates is not None:
        enter, stay = settings.enter, settings.stay
        enter.delay, enter.center, enter.height, enter.bottom, stay.center, stay.height = gates
    if timeout is not None:
        settings.stay.timeout = timeout
    return settings


def pc_settings_with(gates: tuple[float, ...] | None, timeout: float | None) -> 'PlayerSelectorSettings':
    """The PC player selector's settings with these gates and stay timeout; the defaults where None."""
    settings = PlayerSelectorSettings()
    if gates is not None:
        enter, stay = settings.enter, settings.stay
        enter.delay, enter.center, enter.height, enter.bottom, stay.center, stay.height = gates
    if timeout is not None:
        settings.stay.timeout = timeout
    return settings


def camera_players(steps: list[Step], max_players: int, gates: tuple[float, ...] | None, timeout: float | None) -> list[Players]:
    """Each frame's players as the crop Script holds them, one frame after each step's message."""
    inputs = {name: FakeInput() for name in (FRAMES, SETTINGS, TRACKLETS, LAST_POSES)}
    data: bytes = pack_settings(settings_with(gates, timeout))
    inputs[SETTINGS].waiting.append(SimpleNamespace(getData=lambda: data))
    ahead = iter(steps)
    frame = MagicMock(**{'getWidth.return_value': FRAME[0], 'getHeight.return_value': FRAME[1]})

    def next_frame():
        seconds, tracks = next(ahead)
        inputs[TRACKLETS].waiting.append(SimpleNamespace(
            tracklets=[device_tracklet(track) for track in tracks],
            getTimestamp=lambda: SimpleNamespace(total_seconds=lambda: seconds)))
        return frame
    inputs[FRAMES].get = next_frame
    sent: list[Players] = []

    def on_crops(crops) -> None:
        sent.append([(slot, device_id) for slot, device_id, *_ in struct.iter_unpack(CROP_FORMAT, crops.setData.call_args[0][0])])
    outputs: defaultdict = defaultdict(MagicMock)
    outputs[CROPS].send = on_crops
    errors: list[str] = []
    node = SimpleNamespace(inputs=inputs, outputs=outputs, error=errors.append)
    exec(crop_script(*CROP, dai.ImgFrame.Type.BGR888i, 0, max_players),
         {'node': node, 'Tracklet': dai.Tracklet, 'Buffer': MagicMock, 'ImageManipConfig': MagicMock(),
          'RotatedRect': MagicMock(), 'Point2f': MagicMock(), 'Size2f': MagicMock(), 'ImgFrame': MagicMock()})
    assert errors == [''], errors           # the steps ran out, and nothing else went wrong
    return sent


def device_tracklet(track: 'Track'):
    """A track as the device's tracker hands it to the Script."""
    device_id, status, age, x, y, width, height = track
    box = SimpleNamespace(xmin=x, ymin=y, xmax=x + width, ymax=y + height)
    return SimpleNamespace(id=device_id, status=getattr(dai.Tracklet.TrackingStatus, status), age=age,
                           roi=SimpleNamespace(x=x, y=y, width=width, height=height), srcImgDetection=box)


def pc_players(steps: list[Step], max_players: int, gates: tuple[float, ...] | None, timeout: float | None) -> list[Players]:
    """Each frame's players as the PC's player selector holds them after each step's message and its tick, driven on this
    thread."""
    selector = PlayerSelector(pc_settings_with(gates, timeout), 1, max_players)
    emitted: list[TrackletDict[None]] = []
    selector.add_tracklet_callback(emitted.append)
    held: list[Players] = []
    for seconds, tracks in steps:
        message = CameraTracklets(0, seconds, [
            CameraTracklet(cam_id=0, id=device_id, status=TrackingStatus[status], roi=Rect(x, y, width, height), age=age,
                           timestamp=seconds)
            for device_id, status, age, x, y, width, height in tracks], straightened=True)
        selector._run([message, seconds])
        held.append(sorted((slot, t.device_id) for slot, t in emitted[-1].items() if not t.is_removed))
    return held


def grid(rng: random.Random, low: float, high: float) -> float:
    """A value on a 1/64 grid, so a gate is met exactly as often as not."""
    return rng.randint(round(low * 64), round(high * 64)) / 64.0


def random_steps(rng: random.Random, count: int) -> list[Step]:
    """A device tracker's messages as it hands them on: tracks NEW for their first matches, then TRACKED, LOST while
    unmatched, REMOVED once after the lost time, their ids the smallest free; some messages lost, some gaps long."""
    steps: list[Step] = []
    tracks: dict[int, list] = {}            # device id: [status, age, x, y, width, height, last match]
    seconds: float = 0.0
    for _ in range(count):
        seconds += STEP * (rng.choice((1, 1, 1, 1, 2, 3, 16, 64)) if rng.random() < 0.1 else 1)
        for device_id in [d for d, track in tracks.items() if track[0] == 'REMOVED']:
            del tracks[device_id]
        if len(tracks) < 4 and rng.random() < 0.08:
            free: int = min(set(range(8)) - set(tracks))
            width, height = grid(rng, 0.05, 0.5), grid(rng, 0.1, 1.0)
            tracks[free] = ['NEW', 0, grid(rng, 0.0, 1.0 - width), grid(rng, 0.0, 1.0 - height), width, height, seconds]
        for device_id, track in tracks.items():
            if seconds - track[6] > LOST_TIME and track[0] == 'LOST':
                track[0] = 'REMOVED'
            elif rng.random() < (0.85 if track[0] != 'LOST' else 0.3):
                track[1] += 1
                track[0] = 'NEW' if track[1] < 3 else 'TRACKED'
                track[6] = seconds
                if rng.random() < 0.5:      # the box moves by a grid step
                    track[2] = min(max(track[2] + rng.choice((-1, 1)) / 64.0, 0.0), 1.0 - track[4])
                    track[5] = min(max(track[5] + rng.choice((-1, 1)) / 64.0, 1 / 64.0), 1.0 - track[3])
            else:
                track[0] = 'LOST'
        if rng.random() < 0.03:             # a message without one of its tracks
            shown = [d for d in tracks if rng.random() < 0.5]
        else:
            shown = list(tracks)
        steps.append((seconds, [(d, *[tracks[d][n] for n in range(6)]) for d in shown]))
    return steps


def at(seconds: float, *tracks: 'Track') -> 'Step':
    return seconds, list(tracks)


def player(device_id: int, status: str = 'TRACKED', age: int = 10, x: float = 0.375, y: float = 0.25,
           width: float = 0.25, height: float = 0.75) -> 'Track':
    """A track; by default one inside every gate, its box's bottom on the frame's."""
    return device_id, status, age, x, y, width, height


# Scripted players, each case run with the default gates and with `EXACT_GATES`
CASES: dict[str, list['Step']] = {
    'new': [at(0.0, player(1, 'NEW', 0)), at(STEP, player(1, 'NEW', 1)), at(2 * STEP, player(1, 'NEW', 2)),
            at(3 * STEP, player(1))],
    'ties on age, then on the center': [at(n * STEP, player(1, age=5, x=0.25), player(2, age=5, x=0.25), player(3, age=5, x=0.375))
                                        for n in range(4)],
    'ties on age and the center: the lowest id': [at(n * STEP, player(4, age=7), player(2, age=7)) for n in range(4)],
    'the oldest first': [at(n * STEP, player(1, age=3), player(2, age=9, x=0.3125)) for n in range(4)],
    'exactly at the enter gates': [at(n * STEP, player(1, x=0.5, width=0.25, height=0.5, y=0.25)) for n in range(4)],
    'just past the enter gates': [at(n * STEP, player(1, x=0.515625, width=0.25, height=0.484375, y=0.25)) for n in range(4)],
    'exactly at the stay gates': [at(0.0, player(1)), at(STEP, player(1, x=0.625, width=0.25, height=0.25, y=0.5)),
                                  at(2 * STEP, player(1, x=0.6875, width=0.25, height=0.25, y=0.5))],
    'near the edge': [at(n * STEP, player(1, x=0.9375, width=0.0625), player(2, x=0.0, width=0.125)) for n in range(4)],
    'lost to the timeout': [at(0.0, player(1)), at(STEP, player(1, 'LOST')), at(STEP + 2.0, player(1, 'LOST')),
                            at(2 * STEP + 2.0, player(1, 'LOST')), at(3 * STEP + 2.0, player(1, 'REMOVED'))],
    'lost exactly the timeout': [at(0.0, player(1)), at(1.0, player(1, 'LOST')), at(2.0, player(1, 'LOST')),
                                 at(2.0 + STEP, player(1, 'LOST'))],
    'ending': [at(0.0, player(1)), at(STEP, player(1, 'REMOVED')), at(2 * STEP, player(1, 'NEW', 0)),
               at(3 * STEP, player(1, 'NEW', 1))],
    'gone without removed': [at(0.0, player(1)), at(STEP), at(2 * STEP, player(1)), at(3.0), at(3.0 + STEP, player(1))],
    'outside the stay area, then back': [at(0.0, player(1)), at(STEP, player(1, x=0.0)), at(2 * STEP, player(1)),
                                         at(1.0, player(1, x=0.0)), at(3.5, player(1, x=0.0))],
    'a slot freed takes the next': [at(0.0, player(1), player(2, age=3)), at(STEP, player(1, 'REMOVED'), player(2, age=4)),
                                    at(2 * STEP, player(2, age=5))],
    'enter delay from the first frame': [at(n * STEP, player(1, 'NEW', n)) for n in range(5)],
}


@unittest.skipUnless(DEPTHAI_3, "the camera pipeline is built on depthai 3 (.venv)")
class SelectorParityTest(unittest.TestCase):
    """The players the camera's selector and the PC's hold, frame by frame, and when each one ends."""

    def assert_same(self, steps: list[Step], max_players: int, gates: tuple[float, ...] | None,
                    timeout: float | None = None) -> None:
        on_camera: list[Players] = camera_players(steps, max_players, gates, timeout)
        on_pc: list[Players] = pc_players(steps, max_players, gates, timeout)
        for n, (camera, pc) in enumerate(zip(on_camera, on_pc)):
            self.assertEqual(camera, pc, f'frame {n} at {steps[n][0]} s: {steps[n][1]}')
        self.assertEqual(len(on_camera), len(on_pc))

    def test_the_scripted_players(self) -> None:
        for name, steps in CASES.items():
            for gates in (None, EXACT_GATES):
                for max_players in (1, 2):
                    with self.subTest(name, gates=gates, max_players=max_players):
                        self.assert_same(steps, max_players, gates)

    def test_a_shorter_timeout(self) -> None:
        steps: list[Step] = CASES['lost exactly the timeout']
        self.assert_same(steps, 1, None, 1.0)

    def test_random_players(self) -> None:
        rng = random.Random(20261203)
        for seed in range(300):
            steps: list[Step] = random_steps(random.Random(rng.random()), 120)
            gates = EXACT_GATES if seed % 2 else None
            with self.subTest(seed=seed):
                self.assert_same(steps, 1 + seed % 3, gates, (1.0, 1.5, None)[seed % 3])


def random_box(rng: random.Random) -> Rect:
    """A box in the frame, at its edge or past it, tiny or whole."""
    kind: int = rng.randrange(4)
    if kind == 0:
        return Rect(0.0, 0.0, 1.0, 1.0)
    if kind == 1:                           # tiny
        return Rect(rng.random(), rng.random(), rng.uniform(1e-4, 1e-2), rng.uniform(1e-4, 1e-2))
    width, height = rng.uniform(0.01, 1.0), rng.uniform(0.01, 1.0)
    if kind == 2:                           # at an edge
        return Rect(rng.choice((0.0, 1.0 - width)), rng.choice((0.0, 1.0 - height)), width, height)
    return Rect(rng.uniform(-0.2, 1.0), rng.uniform(-0.2, 1.0), width, height)


def pc_crop(box: Rect, frame: tuple[int, int], crop: tuple[int, int], padding: float) -> tuple[float, float, float, float]:
    """The PC crop step's rectangle of a box, px: (x, y, width, height)."""
    roi: Rect = CropStep._roi(crop[0], crop[1], box.zoom(1.0 + padding), *frame)
    return roi.x, roi.y, roi.width, roi.height


def camera_crop(crop_rectangle: Callable, box: Rect, frame: tuple[int, int], crop: tuple[int, int],
                padding: float) -> tuple[float, float, float, float]:
    """The crop Script's rectangle of a box, px: (x, y, width, height)."""
    x, y, width, height = crop_rectangle(box.x, box.y, box.x + box.width, box.y + box.height, *frame, *crop, padding)
    return x - width / 2.0, y - height / 2.0, width, height


def random_points(rng: random.Random) -> list[tuple[float, float, float]]:
    """A pose's 17 points, (x, y, score), some without a score, as the pose model and the gather hand them on."""
    kind: int = rng.randrange(5)
    if kind == 0:
        return [(-1.0, -1.0, 0.0)] * 17
    if kind == 1:                           # one point alone, or all on one line
        x: float = rng.random()
        return [(x, rng.random(), rng.random()) if n < 3 else (-1.0, -1.0, 0.0) for n in range(17)]
    return [(rng.uniform(-0.1, 1.1), rng.uniform(-0.1, 1.1), 0.0 if rng.random() < 0.2 else rng.random())
            for _ in range(17)]


@unittest.skipUnless(DEPTHAI_3, "the camera pipeline is built on depthai 3 (.venv)")
class CropParityTest(unittest.TestCase):
    """The crop of a found player and the box of a lost one's last pose, on the camera and on the PC."""

    def setUp(self) -> None:
        self.scope: dict = camera_scope()

    def test_the_crop_rectangle(self) -> None:
        rng = random.Random(3)
        for n in range(500):
            box: Rect = random_box(rng)
            frame: tuple[int, int] = rng.choice((FRAME, (1280, 800), (640, 512)))
            crop: tuple[int, int] = rng.choice((CROP, (192, 256), (600, 800)))
            padding: float = rng.choice((0.0, 0.25, 1.0, rng.random()))
            with self.subTest(n=n, box=box, frame=frame, crop=crop, padding=padding):
                for camera, pc in zip(camera_crop(self.scope['crop_rectangle'], box, frame, crop, padding),
                                      pc_crop(box, frame, crop, padding)):
                    self.assertAlmostEqual(camera, pc, delta=1e-6 * max(frame))

    def test_the_lost_player_s_box(self) -> None:
        rng = random.Random(5)
        for n in range(500):
            points = random_points(rng)
            with self.subTest(n=n, points=points):
                camera = self.scope['pose_box'](points)
                self.assertEqual(camera, pose_box(points))
                if camera is None:
                    continue
                x0, y0, x1, y1 = camera      # its crop, as each side cuts it
                for a, b in zip(camera_crop(self.scope['crop_rectangle'], Rect(x0, y0, x1 - x0, y1 - y0), FRAME, CROP, 0.25),
                                pc_crop(Rect(x0, y0, x1 - x0, y1 - y0), FRAME, CROP, 0.25)):
                    self.assertAlmostEqual(a, b, delta=1e-6 * max(FRAME))


@unittest.skipUnless(DEPTHAI_3, "the camera pipeline is built on depthai 3 (.venv)")
class DefaultsParityTest(unittest.TestCase):
    """The values both pipelines start from."""

    def test_the_detector_s_thresholds(self) -> None:
        pc: dict = PersonDetectorSettings().to_dict()
        del pc['runner'], pc['detections']     # the PC's run and its readout; the camera's detector runs every frame
        self.assertEqual(CameraPersonDetectorSettings().to_dict(), pc)

    def test_the_selector_s_gates_and_timeout(self) -> None:
        camera, pc = CameraPoseCropSettings(), PlayerSelectorSettings()
        self.assertEqual(camera.enter.to_dict(), pc.enter.to_dict())
        self.assertEqual(camera.stay.to_dict(), pc.stay.to_dict())

    def test_the_crop_s_padding(self) -> None:
        self.assertEqual(CameraPoseCropSettings().padding, PoseDetectorSettings().padding)

    def test_the_lost_time(self) -> None:
        self.assertEqual(LOST_TIME, OC_SORT_LOST_TIME)


class SelectorCopiesTest(unittest.TestCase):
    """The selection's two copies, the camera's (`oak4/stages/player_selection.py`, embedded in the crop Script) and
    the PC's (`perception/player_selection.py`): their functions are the same source, read off the files, as perception
    imports no camera backend."""

    def test_the_functions_are_the_same(self) -> None:
        camera, pc = (functions(ROOT / path) for path in SELECTOR_COPIES)
        self.assertTrue(camera)
        self.assertEqual(camera, pc)


if __name__ == '__main__':
    unittest.main()
