"""The camera pipeline against the PC's pipeline on one recording: how far apart their boxes, tracks, players, keypoints
and masks are. The parity guards (`tests/test_parity.py`) hold the plain rules equal; this measures the stages that
run only on the device: YOLO26n or YOLO26n-seg with its box filtering, the device's OC-SORT, RTMPose-L and the masks.
Run it when either side's model or values change.

    .venv/Scripts/python scripts/perception_parity.py --recording FOLDER --models DIR [--camera-pipeline POSES_L|POSES_MASKS_L]
        [--runtime TRT|ONNX] [--device ID] [--fps FPS] [--start FRAME] [--frames N] [--max-players N]

The OAK4 is fed the recording's first chunk (`--frames` from `--start`, all by default) at `--fps`, its camera pipeline built
by the modules' default settings, straightened on the camera; every frame its tracker ran on then goes, straightened by
its own reading as the uploader does it, through the PC's stages on this thread, one after the other: the person
detector, `OcSortTracker`, `PlayerSelector` and RTMPose-L on the PC's crop of each player found, by their default
settings. `--models` holds the PC's model files (low_flow's engines, for one).

Reported, with numbers in a table:
- boxes: the found tracks' boxes of each frame paired by overlap (IoU 0.3 or more), their IoU, and those on one side
- tracks: of the paired boxes, those whose status differs, and how often the PC's track paired with a camera track
  changes while that one lasts
- players: the slots held in each frame, each player's first and last frame, paired by slot and overlap
- keypoints: the points scored 0.5 or more on both, apart in % of the crop's height: on the camera's own crop (the
  models alone) and on each side's own crop of a player found on both (the pipelines; the camera cuts a frame at the
  box of the tracklets before it, the PC at its own)
- masks (`POSES_MASKS_L`): the players' masks, the camera's against the PC's detector's pixels of its players found
"""

import argparse
import logging
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.camera import CameraFrame, CameraMasks, CameraPoses, CameraResolution, CameraTracklets, NO_SLOT, \
    TrackingStatus, TrackletDict, straight_image  # noqa: E402
from modules.camera.oak4 import Camera, CameraPersonDetectorSettings, CameraPoseCropSettings, \
    RTMPOSE_L_ARCHIVE, get_device_list  # noqa: E402
from modules.perception import CropStep, GpuImage, PersonDetectorModel, PersonDetectorSettings, PoseDetectorModel, \
    PlayerSelector, PlayerSelectorSettings, PoseDetectorSettings, Runtime, person, pose  # noqa: E402
from modules.perception.upload.image_upload import nv12_to_rgb  # noqa: E402
from modules.pose import decode_simcc  # noqa: E402
from modules.recording import ChunkFiles, read_captures  # noqa: E402
from modules.tracker import OcSortTracker  # noqa: E402
from modules.utils import Rect  # noqa: E402
from scripts.oak4_probe import PosesPipeline, ProbeCameraSettings, ProbedCameraPipeline, RecordingClips  # noqa: E402

logger = logging.getLogger(__name__)

OPEN_WAIT: float = 60.0         # s the camera takes at most to open
SAME_BOX: float = 0.3           # the IoU from which two boxes are one player's
MIN_SCORE: float = 0.5          # a keypoint scored lower is not compared
FOUND: tuple[TrackingStatus, ...] = (TrackingStatus.NEW, TrackingStatus.TRACKED)
DETECTORS: dict[ProbedCameraPipeline, PersonDetectorModel] = {ProbedCameraPipeline.POSES_L: PersonDetectorModel.YOLO26N,
                                                              ProbedCameraPipeline.POSES_MASKS_L: PersonDetectorModel.YOLO26N_SEG}


@dataclass
class CameraOutputs:
    """What the camera hands on, by its frame's stamp: each frame's number and the frame without its image, its tracks
    and players, its poses and its mask."""
    frames: dict[float, tuple[int, CameraFrame]]
    tracklets: dict[float, CameraTracklets]
    poses: dict[float, CameraPoses]
    masks: dict[float, CameraMasks]


@dataclass
class PcOutputs:
    """What the PC's stages make of one frame: its found tracks (id, status, box), its players by slot, each found
    player's points (17, 3) normalized to the frame, the points on each of the camera's crops by slot, and its players'
    mask (bool, at the detector's size), None without masks."""
    tracks: list[tuple[int, TrackingStatus, Rect]]
    players: TrackletDict[None]
    points: dict[int, np.ndarray]
    on_camera_crops: dict[int, np.ndarray]
    mask: np.ndarray | None


def run_camera(device_id: str, probed: ProbedCameraPipeline, clips: RecordingClips, fps: float, max_players: int) -> CameraOutputs:
    """The camera fed `clips`, its pipeline by the default settings; everything it hands on."""
    settings = ProbeCameraSettings()
    settings.device.device_id = device_id
    settings.requested_fps = fps
    settings.sensor.resolution = CameraResolution.P800
    settings.initialize()
    camera_pipeline = PosesPipeline(CameraPersonDetectorSettings(), CameraPoseCropSettings(),
                                    max_players, RTMPOSE_L_ARCHIVE, probed == ProbedCameraPipeline.POSES_MASKS_L, None)
    camera = Camera(settings, device=settings.device, imu=settings.imu, sensor=settings.sensor, reprojection=settings.reprojection, clips=clips, pipeline=camera_pipeline)
    outputs = CameraOutputs({}, {}, {}, {})

    def on_frame(frame: CameraFrame) -> None:
        if frame.source_frame is not None:
            outputs.frames[frame.timestamp] = frame.source_frame.number, replace(frame, image=frame.image[:0])
    camera.add_frame_callback(on_frame)
    camera.add_tracklet_callback(lambda message: outputs.tracklets.update({message.timestamp: message}))
    camera_pipeline.add_poses_callback(lambda message: outputs.poses.update({message.timestamp: message}))
    camera_pipeline.add_masks_callback(lambda message: outputs.masks.update({message.timestamp: message}))
    camera.start()
    try:
        clips.hand_info()
        deadline: float = time.perf_counter() + OPEN_WAIT
        while not camera.running and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.05)
        if not camera.running:
            raise RuntimeError('the camera did not open')
        clips.start()
        deadline = time.perf_counter() + 2.0 * len(clips.images) / fps
        while not clips.done and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.5)
            camera.update(time.perf_counter())
        time.sleep(1.0)                                 # what is on its way
        logger.info(f'camera: {len(clips.sent)} frames sent, {len(outputs.frames)} back, {len(outputs.tracklets)} '
                    f'tracker messages, {len(outputs.poses)} pose messages, {len(outputs.masks)} masks; dropped: clips '
                    f'{camera.clip_drops.total}, crops {camera_pipeline.crop_drops.total}, poses {camera_pipeline.pose_drops.total}')
    finally:
        clips.stop()
        camera.stop()
        camera.join(5.0)
    return outputs


class PcPipeline:
    """The PC's stages on this thread, by their default settings: the person detector, OC-SORT, the player selector and
    RTMPose-L on the crop of each player found."""

    def __init__(self, detector_model: PersonDetectorModel, runtime: Runtime, models: Path, max_players: int) -> None:
        detector_settings = PersonDetectorSettings()
        self.pose_settings = PoseDetectorSettings()
        for runner in (detector_settings.runner, self.pose_settings.runner):
            runner.runtime = runtime
            runner.onnx_path = runner.engine_path = models.as_posix()
        detector_settings.initialize()
        self.pose_settings.initialize()
        self.detector = person.PersonDetector(detector_model, detector_settings, 1)     # the one camera
        self.oc_sort = OcSortTracker(0)
        self.player_selector = PlayerSelector(PlayerSelectorSettings(), 1, max_players)
        self.poses = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, self.pose_settings, max_players, 1)     # the one camera
        self.size: tuple[int, int] = self.poses.card.width, self.poses.card.height
        self._detections: list = []
        self._tracklets: list[CameraTracklets] = []
        self._players: list[TrackletDict[None]] = []
        self.detector.add_detection_callback(self._detections.append)
        self.oc_sort.add_tracklet_callback(self._tracklets.append)
        self.player_selector.add_tracklet_callback(self._players.append)
        self.detector.runner.prepare()
        self.poses.runner.prepare()

    def process(self, image: np.ndarray, timestamp: float, camera_crops: dict[int, Rect]) -> PcOutputs:
        """One straightened NV12 frame, captured at `timestamp`; `camera_crops` the camera's crop boxes by slot,
        normalized, to run the pose model on too."""
        rows, width = image.shape[0] * 2 // 3, image.shape[1]
        gpu: torch.Tensor = torch.from_numpy(image).cuda()
        rgb: torch.Tensor = nv12_to_rgb(gpu[:rows], gpu[rows:]).to(dtype=torch.float16)
        ready = torch.cuda.Event()
        ready.record()
        self.detector.process({0: GpuImage(0, timestamp, rgb, ready)})
        detection = self._detections[-1]
        self.oc_sort.submit_detection(detection)
        message: CameraTracklets = self._tracklets[-1]
        self.player_selector._run([message, timestamp])
        players: TrackletDict[None] = self._players[-1]
        found: dict[int, Rect] = {slot: t.roi for slot, t in players.items() if t.status in FOUND}
        rois: dict[int, Rect] = {slot: self._roi(box.zoom(1.0 + self.pose_settings.padding), width, rows) for slot, box in found.items()}
        rois.update({-1 - slot: box.denormalized(Rect(0.0, 0.0, float(width), float(rows))) for slot, box in camera_crops.items()})
        points: dict[int, np.ndarray] = self._points(rgb, rois, width, rows)
        mask: np.ndarray | None = None
        if detection.mask is not None:
            boxes: list[tuple[float, float, float, float]] = [(b.x, b.y, b.width, b.height) for b in detection.boxes]
            indices: list[int] = [boxes.index((r.x, r.y, r.width, r.height)) for r in found.values()
                                  if (r.x, r.y, r.width, r.height) in boxes]
            mask = np.isin(detection.mask, indices)
        return PcOutputs([(t.id, t.status, t.roi) for t in message.tracklets if t.status in FOUND], players,
                         {slot: p for slot, p in points.items() if slot >= 0},
                         {-1 - slot: p for slot, p in points.items() if slot < 0}, mask)

    def _roi(self, box: Rect, width: int, height: int) -> Rect:
        return CropStep._roi(*self.size, box, width, height)

    def _points(self, rgb: torch.Tensor, rois: dict[int, Rect], width: int, height: int) -> dict[int, np.ndarray]:
        """The points of each crop (px, in `rgb`), normalized to the frame, with their scores."""
        if not rois:
            return {}
        model_width, model_height = self.size
        result: dict[int, np.ndarray] = {}
        for key, roi in rois.items():           # one at a time: the engine's batch is the app's max_players
            crop: torch.Tensor = CropStep._crop(*self.size, rgb, roi)
            torch.cuda.current_stream().synchronize()
            found, scores = decode_simcc(*self.poses._infer([crop], None))
            x = (roi.x + found[0, :, 0] / model_width * roi.width) / width
            y = (roi.y + found[0, :, 1] / model_height * roi.height) / height
            result[key] = np.stack([x, y, scores[0]], axis=1)
        return result


def iou(a: Rect, b: Rect) -> float:
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.width, b.x + b.width), min(a.y + a.height, b.y + b.height)
    inside: float = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union: float = a.width * a.height + b.width * b.height - inside
    return inside / union if union > 0.0 else 0.0


def pairs(a: list[Rect], b: list[Rect]) -> list[tuple[int, int, float]]:
    """The boxes of `a` and `b` paired, highest overlap first, from `SAME_BOX` up: (index in a, index in b, IoU)."""
    candidates = sorted(((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    taken_a: set[int] = set()
    taken_b: set[int] = set()
    found: list[tuple[int, int, float]] = []
    for overlap, i, j in candidates:
        if overlap >= SAME_BOX and i not in taken_a and j not in taken_b:
            taken_a.add(i)
            taken_b.add(j)
            found.append((i, j, overlap))
    return found


def apart(camera: np.ndarray, pc: np.ndarray, size: tuple[int, int], height: float) -> list[float]:
    """The points scored `MIN_SCORE` or more on both, apart in % of `height` (px); both normalized to a frame of
    `size` (px)."""
    both = (camera[:, 2] >= MIN_SCORE) & (pc[:, 2] >= MIN_SCORE)
    return [float(d) for d in np.hypot(*((camera[both, :2] - pc[both, :2]) * np.asarray(size)).T) / height * 100.0]


def runs(held: list[tuple[int, dict[int, int]]]) -> list[tuple[int, int, int]]:
    """Each player of frames' held slots (number, {slot: device id}) as (slot, first, last frame number)."""
    players: list[tuple[int, int, int]] = []
    open_: dict[int, tuple[int, int, int]] = {}          # slot: (device id, first, last)
    for number, slots in held:
        for slot in list(open_):
            if slots.get(slot) != open_[slot][0]:
                players.append((slot, open_[slot][1], open_[slot][2]))
                del open_[slot]
        for slot, device_id in slots.items():
            first: int = open_[slot][1] if slot in open_ else number
            open_[slot] = device_id, first, number
    players.extend((slot, first, last) for slot, (_, first, last) in open_.items())
    return sorted(players, key=lambda p: p[1])


def spread(values: list[float], digits: int = 2) -> str:
    if not values:
        return '-'
    v = np.asarray(values)
    return f'{v.mean():.{digits}f} / {np.percentile(v, 95):.{digits}f} / {v.max():.{digits}f}'


def low(values: list[float], digits: int = 3) -> str:
    if not values:
        return '-'
    v = np.asarray(values)
    return f'{v.mean():.{digits}f} / {np.percentile(v, 5):.{digits}f} / {v.min():.{digits}f}'


def compare(camera: CameraOutputs, pc: dict[float, PcOutputs], numbers: dict[float, int],
            size: tuple[int, int]) -> list[tuple[str, str, str]]:
    """The table's rows: (measure, value, what the value is); `size` the frame's, px."""
    stamps: list[float] = sorted(pc)
    box_iou: list[float] = []
    only_camera = only_pc = status_differs = paired = 0
    partner: dict[int, int] = {}            # each found camera track's PC track, while it lasts
    changes = 0
    for stamp in stamps:
        cam = [t for t in camera.tracklets[stamp].tracklets if t.status in FOUND]
        ours = pc[stamp].tracks
        matched = pairs([t.roi for t in cam], [roi for _, _, roi in ours])
        only_camera += len(cam) - len(matched)
        only_pc += len(ours) - len(matched)
        for i, j, overlap in matched:
            paired += 1
            box_iou.append(overlap)
            status_differs += int(cam[i].status != ours[j][1])
            if cam[i].id in partner and partner[cam[i].id] != ours[j][0]:
                changes += 1
            partner[cam[i].id] = ours[j][0]
        for tracklet in camera.tracklets[stamp].tracklets:     # its id is free for a new track
            if tracklet.status == TrackingStatus.REMOVED:
                partner.pop(tracklet.id, None)

    held_camera: list[tuple[int, dict[int, int]]] = []
    held_pc: list[tuple[int, dict[int, int]]] = []
    for stamp in stamps:
        players = camera.tracklets[stamp].players or {}
        held_camera.append((numbers[stamp], {slot: t.device_id for slot, t in players.items() if not t.is_removed}))
        held_pc.append((numbers[stamp], {slot: t.device_id for slot, t in pc[stamp].players.items() if not t.is_removed}))
    slots_differ: int = sum(set(a) != set(b) for (_, a), (_, b) in zip(held_camera, held_pc))
    camera_runs, pc_runs = runs(held_camera), runs(held_pc)
    starts: list[float] = []
    ends: list[float] = []
    left: list[tuple[int, int, int]] = list(pc_runs)
    for slot, first, last in camera_runs:
        overlapping = [r for r in left if r[0] == slot and r[1] <= last and first <= r[2]]
        if not overlapping:
            continue
        best = max(overlapping, key=lambda r: min(last, r[2]) - max(first, r[1]))
        left.remove(best)
        starts.append(abs(best[1] - first))
        ends.append(abs(best[2] - last))

    same_crop: list[float] = []
    pipelines: list[float] = []
    compared_crops = compared_players = 0
    for stamp in stamps:
        message: CameraPoses | None = camera.poses.get(stamp)
        if message is None:
            continue
        cam_players = camera.tracklets[stamp].players or {}
        ours = pc[stamp]
        for camera_pose in message.poses:
            if camera_pose.box is None or not np.isfinite(camera_pose.keypoints).all():
                continue
            height: float = camera_pose.box.height * size[1]
            if camera_pose.track_id in ours.on_camera_crops:
                compared_crops += 1
                same_crop.extend(apart(camera_pose.keypoints, ours.on_camera_crops[camera_pose.track_id], size, height))
            held = cam_players.get(camera_pose.track_id)
            if held is None or held.status not in FOUND:
                continue
            for slot, points in ours.points.items():
                if iou(held.roi, ours.players[slot].roi) >= SAME_BOX:
                    compared_players += 1
                    pipelines.extend(apart(camera_pose.keypoints, points, size, height))
                    break

    posed: int = sum(stamp in camera.poses for stamp in stamps)
    camera_poses: int = sum(len(camera.poses[stamp].poses) for stamp in stamps if stamp in camera.poses)
    rows: list[tuple[str, str, str]] = [
        ('Frames compared', f'{len(stamps)}', 'frames the camera\'s tracker ran on'),
        ('Camera poses', f'{posed} / {camera_poses}', 'frames with a pose message / poses in them'),
        ('Box IoU', low(box_iou), f'mean / p5 / lowest, {paired} paired boxes'),
        ('Boxes on one side', f'{only_camera} / {only_pc}', 'camera alone / PC alone'),
        ('Status differs', f'{status_differs}', 'of the paired boxes'),
        ('Track partner changes', f'{changes}', "the PC's track paired with a camera track changes"),
        ('Frames whose slots differ', f'{slots_differ}', 'the slots held'),
        ('Players', f'{len(camera_runs)} / {len(pc_runs)}', f'camera / PC, {len(starts)} paired'),
        ('Frames with players', f'{sum(bool(s) for _, s in held_camera)} / {sum(bool(s) for _, s in held_pc)}',
         'camera / PC, a player held, found or lost'),
        ('Player start apart', spread(starts, 1), 'frames, mean / p95 / max'),
        ('Player end apart', spread(ends, 1), 'frames, mean / p95 / max'),
        ('Keypoints, same crop', spread(same_crop), f'% of the crop\'s height, mean / p95 / max, {compared_crops} crops'),
        ('Keypoints, own crops', spread(pipelines), f'% of the crop\'s height, mean / p95 / max, {compared_players} players'),
    ]
    masks_iou: list[float] = []
    one_side = 0
    for stamp in stamps:
        ours_mask = pc[stamp].mask
        theirs = camera.masks.get(stamp)
        if ours_mask is None or theirs is None or theirs.image is None:
            continue
        cam_mask: np.ndarray = theirs.image != NO_SLOT
        if cam_mask.shape != ours_mask.shape:
            cam_mask = cv2.resize(cam_mask.astype(np.uint8), ours_mask.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        union = int((cam_mask | ours_mask).sum())
        if union == 0:
            continue
        if not cam_mask.any() or not ours_mask.any():
            one_side += 1
            continue
        masks_iou.append(float((cam_mask & ours_mask).sum()) / union)
    if masks_iou or one_side:
        rows.append(('Mask IoU', low(masks_iou), f'mean / p5 / lowest, {len(masks_iou)} frames'))
        rows.append(('Masks on one side', f'{one_side}', 'frames with a player mask on one side only'))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the camera pipeline against the PC's pipeline on one recording")
    parser.add_argument('--recording', required=True, help='a recording folder')
    parser.add_argument('--models', required=True, help="the folder of the PC's model files")
    parser.add_argument('--camera-pipeline', choices=[c.name for c in DETECTORS], default=ProbedCameraPipeline.POSES_L.name)
    parser.add_argument('--runtime', choices=[r.name for r in Runtime], default=Runtime.TRT.name)
    parser.add_argument('--device', default='', help='the OAK4; the first found when left out')
    parser.add_argument('--fps', type=float, default=50.0)
    parser.add_argument('--start', type=int, default=0, help='the first frame fed')
    parser.add_argument('--frames', type=int, default=0, help='the frames fed; 0, all from --start')
    parser.add_argument('--max-players', type=int, default=1)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    probed: ProbedCameraPipeline = ProbedCameraPipeline[args.camera_pipeline]
    folder = Path(args.recording)

    devices: list[str] = get_device_list(verbose=True)
    if not devices:
        logger.error('no OAK4 found')
        return 1
    total: int = len(read_captures(ChunkFiles(folder, 0, 0)).lines) - args.start
    frames: int = min(args.frames or total, total)
    clips = RecordingClips(folder, args.fps, frames / args.fps, args.start, 0.0)
    started: float = time.perf_counter()
    camera: CameraOutputs = run_camera(args.device or devices[0], probed, clips, args.fps, args.max_players)
    logger.info(f'camera run: {time.perf_counter() - started:.0f} s')

    pipeline = PcPipeline(DETECTORS[probed], Runtime[args.runtime], Path(args.models), args.max_players)
    numbers: dict[float, int] = {}
    pc: dict[float, PcOutputs] = {}
    size: tuple[int, int] = (0, 0)
    started = time.perf_counter()
    for stamp in sorted(camera.tracklets):
        if stamp not in camera.frames:
            continue
        number, frame = camera.frames[stamp]
        image: np.ndarray = straight_image(replace(frame, image=clips.images[number]))
        size = image.shape[1], image.shape[0] * 2 // 3
        poses: CameraPoses | None = camera.poses.get(stamp)
        crops: dict[int, Rect] = {p.track_id: p.box for p in poses.poses if p.box is not None} if poses is not None else {}
        numbers[stamp] = number
        pc[stamp] = pipeline.process(image, stamp, crops)
    logger.info(f'PC pass: {len(pc)} frames in {time.perf_counter() - started:.0f} s')

    rows = compare(camera, pc, numbers, size)
    widths = [max(len(row[n]) for row in rows + [('Measure', 'Value', 'What')]) for n in range(3)]
    print(f'\n{probed.name} on {folder.name}, {len(clips.images)} frames from {args.start} at {args.fps:g} fps, '
          f'max_players {args.max_players}, the PC on {args.runtime}')
    for row in [('Measure', 'Value', 'What'), tuple('-' * w for w in widths)] + rows:
        print('| ' + ' | '.join(cell.ljust(w) for cell, w in zip(row, widths)) + ' |')
    return 0


if __name__ == '__main__':
    sys.exit(main())
