"""Inference benchmark: an app's models through their model workers, without cameras or the app.

    python scripts/model_benchmark.py --app white_space
    python scripts/model_benchmark.py --app hd_trio --runtime onnx --reference logs/<earlier>.npz
    python scripts/model_benchmark.py --app hd_trio --models person

Loads the app's startup settings file for the models it enables and its batch size (the players), takes the models
named by `--pose-model` and `--person-model` as an app picks them in code, feeds the same seeded crops (or `--image`) at the model's size (the segmentation's at
`--segmentation-rows` by 3:4, as the app cuts them from its camera's rows) one batch at a time,
and times every batch: the worker's own process time and the latency from submit to callback. The
detectors (`person`, `face`, named with `--models`) take one uploaded camera image a run, `--detector-image`
(the face test's photo by default). Writes
`logs/inference_<app>_<type>_<date>_<time>.json` in the timing report's format, so
`scripts/timing_compare.py` compares two of them, with the GPU memory each model takes, and an
`.npz` of the last batch's outputs; `--reference` compares those with an earlier `.npz`.
"""

import importlib
import json
import logging
import sys
import time
from argparse import ArgumentParser
from datetime import datetime
from functools import partial
from pathlib import Path
from threading import Event
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import modules.perception as perception  # noqa: E402
from modules.camera import CameraFrame, FrameType  # noqa: E402
from modules.perception import FaceDetectorModel, GpuImage, ImageUpload, PersonDetectorModel, PersonSegmenterModel, PoseDetectorModel, Runtime, crop, pose, segmentation  # noqa: E402
from modules.pose import BBox, Frame, FrameDict, Points2D  # noqa: E402
from modules.settings import BaseSettings, SettingsStore  # noqa: E402
from modules.utils import PerformanceTimer, Rect, timing  # noqa: E402

logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
READY_TIMEOUT = 120.0   # seconds a model may take to load
RESULT_TIMEOUT = 5.0    # seconds a batch may take


def _pose_output(frames: FrameDict) -> dict[str, np.ndarray]:
    ordered = [frames[track_id] for track_id in sorted(frames)]
    return {'points': np.stack([f[Points2D].values for f in ordered]), 'scores': np.stack([f[Points2D].scores for f in ordered])}


def _segmentation_output(images: segmentation.ImageDict) -> dict[str, np.ndarray]:
    ordered = [images[track_id] for track_id in sorted(images)]
    for image in ordered:       # written on the segmentation's stream
        if image.ready is not None:
            torch.cuda.current_stream().wait_event(image.ready)
    masks: list[torch.Tensor] = [i.mask for i in ordered if i.mask is not None]          # the benchmark drops none
    foregrounds: list[torch.Tensor] = [i.foreground for i in ordered if i.foreground is not None]
    return {'mask': torch.stack(masks).float().cpu().numpy(), 'fgr': torch.stack(foregrounds).float().cpu().numpy()}


def _person_output(detection: Any) -> dict[str, np.ndarray]:
    return {'boxes': np.array([[b.x, b.y, b.width, b.height] for b in detection.boxes], np.float32).reshape(-1, 4),
            'scores': np.array(detection.scores, np.float32)}


def _face_output(frame: Any) -> dict[str, np.ndarray]:
    return {'boxes': np.array([f.bbox for f in frame.faces], np.float32).reshape(-1, 4),
            'landmarks': np.array([f.landmarks for f in frame.faces], np.float32).reshape(-1, 106, 2)}


# name, the worker class, how its results are registered and read
MODELS: list[tuple[str, type, Callable[[Any, Callable[[Any], None]], None], Callable[[Any], dict[str, np.ndarray]]]] = [
    ('pose', pose.PoseDetector, lambda p, cb: p.add_pose_set_callback(lambda poses, _timestamps: cb(poses)), _pose_output),
    ('segmentation', segmentation.PersonSegmenter, lambda p, cb: p.add_segmentation_callback(lambda _poses, images: cb(images)), _segmentation_output),
]
# name, the worker class, how its results are registered and read; on a whole image
DETECTORS: list[tuple[str, type, Callable[[Any, Callable[[Any], None]], None], Callable[[Any], dict[str, np.ndarray]]]] = [
    ('person', perception.person.PersonDetector, lambda p, cb: p.add_detection_callback(cb), _person_output),
    ('face', perception.face.FaceDetector, lambda p, cb: p.add_face_callback(cb), _face_output),
]
DETECTOR_IMAGE: Path = Path('modules/perception/face/tests/data/face.jpg')


# An app's default startup file, where it is not studio
DEFAULT_STARTUP: dict[str, str] = {'smile': 'Smile', 'low_flow': 'settings'}

# The settings groups of a model, by its path in the app's setup: the one its thresholds sit in, where it has one, and
# the PC's
GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    'pose':         {'low_flow': ('perception.pc.pose',), '': ('pc.pose',)},
    'segmentation': {'low_flow': ('perception.pc.segmentation',), '': ('pc.segmentation',)},
    'person':       {'low_flow': ('perception.person_detector', 'perception.pc.person_detector'),
                     '': ('camera.person_detector', 'pc.person_detector')},
    'face':         {'': ('camera.face_detector',)},
}


def model_groups(app: str, name: str, app_settings: BaseSettings) -> list[BaseSettings] | None:
    """The settings groups of the model `name` in the app's setup, the PC's last; None when the app has not the model."""
    groups: list[BaseSettings] = []
    for path in GROUPS[name].get(app, GROUPS[name]['']):
        group: Any = app_settings
        for part in path.split('.'):
            group = getattr(group, part, None)
        if group is None:
            return None
        groups.append(group)
    return groups


def load_app_settings(app: str) -> BaseSettings:
    """The app's setup with its startup files loaded, as the app's main builds it."""
    settings = importlib.import_module(f"apps.{app}.settings").Settings()
    SettingsStore(f"apps/{app}/data/settings", DEFAULT_STARTUP.get(app, 'studio')).load_startup(settings)
    settings.initialize()
    return settings.setup


def model_settings(app_group: BaseSettings, runtime: Runtime) -> BaseSettings:
    """A standalone copy of a model's settings group on the requested runtime.

    Its model files are the app's: the ONNX files in the repo's `data/models`, the engines in the app's model folder.
    """
    copy = type(app_group)()
    for name in ('onnx_path', 'engine_path'):
        if hasattr(app_group, name):
            setattr(copy, name, getattr(app_group, name))
    copy.runtime = runtime
    copy.initialize()
    return copy


def make_batch(batch: int, width: int, height: int, image: Path | None, seed: int) -> tuple[FrameDict, crop.CropImageDict]:
    """The batch's poses and their crops: (3, H, W) float16 RGB [0, 1] on the GPU, as the crop extractor gives."""
    if image is not None:
        import cv2
        bgr = cv2.imread(str(image))
        if bgr is None:
            raise FileNotFoundError(image)
        rgb = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        base = np.ascontiguousarray(rgb.transpose(2, 0, 1)).astype(np.float32) / 255.0
    else:
        base = np.random.default_rng(seed).random((3, height, width), dtype=np.float32)
    curr = torch.from_numpy(base).to('cuda', torch.float16)
    torch.cuda.synchronize()
    box = BBox.from_rect(Rect(0.0, 0.0, 1.0, 1.0))
    poses: FrameDict = {i: Frame(track_id=i, cam_id=0, timestamp=0.0, features={BBox: box}) for i in range(batch)}
    crops: crop.CropImageDict = {i: crop.Image(crop=curr.clone(), ready=None) for i in range(batch)}
    torch.cuda.synchronize()
    return poses, crops


def gpu_used_mb() -> float:
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1024 / 1024


def run_model(name: str, worker_class: Callable[..., Any], add_callback: Callable, read_output: Callable, settings: BaseSettings,
              max_players: int, model: str, crop_w: int, crop_h: int, warmup: int, iterations: int, image: Path | None,
              seed: int) -> tuple[dict[str, np.ndarray], float, dict[str, dict[str, float]]]:
    """Time one model; returns the last batch's outputs, the GPU memory its worker took (MB) and the timers' stats
    (the worker's own and the latency).

    The stats are read here, while the timers live: the session holds them weakly.
    """
    label = f"{name} {settings.runtime.name} {model} b{max_players}"
    latency_timer = PerformanceTimer(name=f"{label} latency")

    memory_before = gpu_used_mb()
    worker = worker_class(settings, max_players)
    result: dict[str, Any] = {}
    done = Event()

    def on_output(output: Any) -> None:
        result['output'] = output
        done.set()

    add_callback(worker, on_output)
    worker.start()
    outputs: dict[str, np.ndarray] = {}
    try:
        deadline = time.perf_counter() + READY_TIMEOUT
        while not worker.is_ready:
            if time.perf_counter() > deadline:
                raise RuntimeError(f"{label}: model not ready ({settings.model_file(model)})")
            time.sleep(0.05)
        memory_mb = gpu_used_mb() - memory_before

        poses, crops = make_batch(max_players, crop_w, crop_h, image, seed)
        timestamps: list[dict[int, float]] = [{0: 0.0}] if name == 'pose' else []      # a pose set names its images
        for i in range(warmup + iterations):
            done.clear()
            start = time.perf_counter()
            worker.submit(poses, crops, *timestamps)
            if not done.wait(RESULT_TIMEOUT):
                raise RuntimeError(f"{label}: no result for batch {i + 1}")
            latency_ms = (time.perf_counter() - start) * 1000.0
            if i == warmup:
                PerformanceTimer.start_session()
            if i >= warmup:
                latency_timer.add_time(latency_ms, report=False)
        outputs = {f"{name}/{k}": v for k, v in read_output(result['output']).items()}
    finally:
        worker.stop()
    return outputs, memory_mb, PerformanceTimer.stop_session()


def detector_settings(app_group: BaseSettings, runtime: Runtime) -> BaseSettings:
    """A standalone copy of a detector's settings on the requested runtime: its model files as the app's, its
    thresholds as the settings file's, on."""
    copy = type(app_group)()
    for name in ('onnx_path', 'engine_path', 'confidence', 'overlap', 'threshold', 'pitch_zero'):
        if hasattr(app_group, name):
            setattr(copy, name, getattr(app_group, name))
    copy.runtime = runtime
    if hasattr(copy, 'enabled'):
        copy.enabled = True
    copy.initialize()
    return copy


def uploaded_image(path: Path) -> GpuImage:
    """A camera image as the uploader hands it on, on the GPU with its written event."""
    import cv2
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    frame = CameraFrame(0, FrameType.VIDEO, bgr, 1.0, straightened=True)
    images, ready = ImageUpload().upload([frame], torch.cuda.Stream())
    torch.cuda.synchronize()
    return GpuImage(0, 1.0, images[0], ready, frame)


def run_detector(name: str, worker_class: Callable[..., Any], add_callback: Callable, read_output: Callable, settings: BaseSettings,
                 warmup: int, iterations: int, image_path: Path) -> tuple[dict[str, np.ndarray], float, dict[str, dict[str, float]]]:
    """Time one detector on one uploaded image a run, as `run_model` times a crop model."""
    label = f"{name} {settings.runtime.name} image"
    latency_timer = PerformanceTimer(name=f"{label} latency")
    memory_before = gpu_used_mb()
    worker = worker_class(settings)
    result: dict[str, Any] = {}
    done = Event()

    def on_output(output: Any) -> None:
        result['output'] = output
        done.set()

    add_callback(worker, on_output)
    worker.start()
    outputs: dict[str, np.ndarray] = {}
    try:
        deadline = time.perf_counter() + READY_TIMEOUT
        while not worker.is_ready:
            if time.perf_counter() > deadline:
                raise RuntimeError(f"{label}: model not ready")
            time.sleep(0.05)
        memory_mb = gpu_used_mb() - memory_before
        image: GpuImage = uploaded_image(image_path)
        for i in range(warmup + iterations):
            done.clear()
            start = time.perf_counter()
            worker.submit(image)
            if not done.wait(RESULT_TIMEOUT):
                raise RuntimeError(f"{label}: no result for image {i + 1}")
            latency_ms = (time.perf_counter() - start) * 1000.0
            if i == warmup:
                PerformanceTimer.start_session()
            if i >= warmup:
                latency_timer.add_time(latency_ms, report=False)
        outputs = {f"{name}/{k}": v for k, v in read_output(result['output']).items()}
    finally:
        worker.stop()
    return outputs, memory_mb, PerformanceTimer.stop_session()


def compare_outputs(outputs: dict[str, np.ndarray], reference: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Max and mean absolute difference per output that both have."""
    agreement: dict[str, dict[str, float]] = {}
    for name in sorted(set(outputs) & set(reference)):
        if outputs[name].shape != reference[name].shape:
            agreement[name] = {'shape_mismatch': 1.0}
            continue
        diff = np.abs(outputs[name].astype(np.float64) - reference[name].astype(np.float64))
        agreement[name] = {'max_abs': float(diff.max()), 'mean_abs': float(diff.mean())}
    return agreement


def main() -> None:
    assert __doc__ is not None
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--app', required=True, choices=['white_space', 'hd_trio', 'low_flow', 'smile'])
    parser.add_argument('--runtime', default='trt', choices=['trt', 'onnx'])
    parser.add_argument('--iterations', type=int, default=1000, help='timed batches per model')
    parser.add_argument('--warmup', type=int, default=100, help='untimed batches per model first')
    parser.add_argument('--image', type=Path, default=None, help='a photo to crop from instead of seeded noise')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--models', nargs='*', default=None, help='the models to run, enabled or not (pose, segmentation, person, face); default the enabled crop models')
    parser.add_argument('--segmentation-rows', type=int, default=800, help="the camera's rows the segmentation's crops are cut at (default 800, low_flow's)")
    parser.add_argument('--pose-model', default=PoseDetectorModel.RTMPOSE_L.name, choices=[m.name for m in PoseDetectorModel],
                        help='the pose model')
    parser.add_argument('--person-model', default=PersonDetectorModel.YOLO26N.name, choices=[m.name for m in PersonDetectorModel],
                        help='the person detector')
    parser.add_argument('--detector-image', type=Path, default=DETECTOR_IMAGE, help='the photo the detectors run on')
    parser.add_argument('--reference', type=Path, default=None, help='an earlier .npz to compare the outputs with')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s %(message)s")

    runtime = Runtime.ONNX if args.runtime == 'onnx' else Runtime.TRT
    app_settings = load_app_settings(args.app)
    stats: dict[str, dict[str, float]] = {}
    memory: dict[str, float] = {}
    outputs: dict[str, np.ndarray] = {}
    for name, worker_class, add_callback, read_output in MODELS:
        groups = model_groups(args.app, name, app_settings)
        if groups is None or (args.models is None and not getattr(groups[-1], 'enabled', True)) \
                or (args.models is not None and name not in args.models):
            continue
        settings = model_settings(groups[-1], runtime)
        max_players: int = app_settings.max_players      # the batch: the app's players
        crop_worker: Callable[..., Any]
        if name == 'segmentation':
            model_name: str = PersonSegmenterModel.RVM.card.name
            crop_w, crop_h = segmentation.crop_size(args.segmentation_rows)
            crop_worker = partial(worker_class, PersonSegmenterModel.RVM, crop_size=(crop_w, crop_h))
        else:
            pose_model = PoseDetectorModel[args.pose_model]
            model_name, crop_w, crop_h = pose_model.card.name, pose_model.card.width, pose_model.card.height
            crop_worker = partial(worker_class, pose_model)
        logger.info("%s: %s, batch %d, crop %dx%d", name, model_name, max_players, crop_w, crop_h)
        model_outputs, memory_mb, model_stats = run_model(name, crop_worker, add_callback, read_output, settings, max_players, model_name,
                                                          crop_w, crop_h,
                                                          args.warmup, args.iterations, args.image, args.seed)
        stats.update(model_stats)
        memory[name] = memory_mb
        outputs.update(model_outputs)

    for name, worker_class, add_callback, read_output in DETECTORS:
        groups = model_groups(args.app, name, app_settings)
        if groups is None or args.models is None or name not in args.models:
            continue
        settings = detector_settings(groups[-1], runtime)
        worker: Callable[..., Any] = partial(worker_class, PersonDetectorModel[args.person_model], groups[0]) \
            if name == 'person' else partial(worker_class, FaceDetectorModel.SCRFD_10G)
        logger.info("%s: %s, image %s", name, type(settings).__name__, args.detector_image)
        model_outputs, memory_mb, model_stats = run_detector(name, worker, add_callback, read_output, settings,
                                                             args.warmup, args.iterations, args.detector_image)
        stats.update(model_stats)
        memory[name] = memory_mb
        outputs.update(model_outputs)

    LOG_DIR.mkdir(exist_ok=True)
    stem = f"inference_{args.app}_{args.runtime}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    np.savez_compressed(LOG_DIR / f"{stem}.npz", **outputs)  # pyright: ignore[reportArgumentType]
    report = {
        'app': args.app,
        'runtime': args.runtime,
        'iterations': args.iterations,
        'warmup': args.warmup,
        'input': str(args.image) if args.image else f"seed {args.seed}",
        'commit': timing.git_commit(),
        'gpu': torch.cuda.get_device_name(),
        'packages': timing.package_versions(),
        'gpu_memory_mb': memory,
        'timers': stats,
    }
    if args.reference is not None:
        with np.load(args.reference) as reference:
            report['agreement'] = compare_outputs(outputs, dict(reference))
        for name, values in report['agreement'].items():
            logger.info("agreement %-24s %s", name, ", ".join(f"{k} {v:.5f}" for k, v in values.items()))
    (LOG_DIR / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, values in stats.items():
        logger.info("%-44s mean %7.3f  p50 %7.3f  p99 %7.3f ms", name, values['mean'], values['p50'], values['p99'])
    logger.info("Report: %s", LOG_DIR / f"{stem}.json")


if __name__ == '__main__':
    main()
