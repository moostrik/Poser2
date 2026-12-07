"""The face detector: the faces of uploaded images, through SCRFD and the 106-point landmarks, on TensorRT or ONNX
Runtime.

It takes the uploaded images (`GpuImage`), so nothing of an image is worked on the CPU: it is fitted into SCRFD's
square input on the GPU (scaled to fit, top left, as insightface letterboxes it), and each face's square crop of 1.5
times its box, leveled by its roll, is cut for the landmarks on the GPU too, all of an image's faces as one batch.
Out goes a `FaceFrame` per image: its faces with what their points measure (`measures`), and the image they were
found in, carried unread. A newer image of a camera drops one still waiting, and the dropped one's frame goes on
without faces in its place.

Its stream, `faces`, is metered per camera where the model ran, never where an image was dropped, against the rate of
the images handed to it, on the app's tick; gray while none come."""

import logging
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from modules.camera import StreamMeter, update_readout
from modules.utils import FPS, Broadcast, DropWarning, PerformanceTimer

from ..runner import Engine, Runner, make_engine
from ..models import FaceDetectorCard, FaceDetectorModel
from ..upload import GpuImage
from .decode import decode
from .face_frame import Face, FaceFrame, FaceFrameCallback
from .measures import eye_distance, eye_openness, head_pose
from .settings import FaceDetectorSettings

logger = logging.getLogger(__name__)

INPUT_MEAN: float = 127.5
INPUT_STD: float = 128.0
CROP_SCALE: float = 1.5
LANDMARK_COUNT: int = 106


def landmark_matrix(face_box: np.ndarray, roll: float, size: int) -> np.ndarray:
    """The affine (2 x 3) from the image to a face's landmark input: the square of `CROP_SCALE` times the box, about
    its center, rotated by `roll` degrees to level the eyes, `size` wide."""
    x0, y0, x1, y1 = face_box
    center: tuple[float, float] = (float(x0 + x1) * 0.5, float(y0 + y1) * 0.5)
    scale: float = size / (max(float(x1 - x0), float(y1 - y0)) * CROP_SCALE)
    matrix: np.ndarray = cv2.getRotationMatrix2D(center, roll, scale)
    matrix[0, 2] += size * 0.5 - center[0]
    matrix[1, 2] += size * 0.5 - center[1]
    return matrix


class FaceDetector:
    """The model's steps, run by its runner (`Runner`) on its own thread and stream. The detection runs one image; the
    landmarks run an image's best-scored faces, up to `landmarks_max_batch`, and the rest go on with their landmarks
    and eyes NaN, counted (`DropWarning`)."""

    def __init__(self, model: FaceDetectorModel, settings: FaceDetectorSettings,
                 landmarks_max_batch: int, num_cams: int) -> None:
        self.settings: FaceDetectorSettings = settings
        self._meters: list[StreamMeter] = [StreamMeter(settings.faces, 'faces') for _ in range(num_cams)]
        self._images: list[FPS] = [FPS() for _ in range(num_cams)]     # each camera's images handed to it
        self.runner: Runner[GpuImage] = Runner(self, settings.runner, "FaceDetector")
        self._stream: torch.cuda.Stream | None = None
        self.card: FaceDetectorCard = model.card
        self.landmarks_max_batch: int = landmarks_max_batch
        self._landmarks_warning: DropWarning = DropWarning('FaceDetector', f'faces past {landmarks_max_batch} without landmarks')
        self._detection: Engine = make_engine(settings.runner.runtime, settings.runner.model_file(self.card.detection.name), 1)
        self._landmarks: Engine = make_engine(settings.runner.runtime, settings.runner.model_file(self.card.landmarks.name),
                                              landmarks_max_batch)
        self._callbacks: Broadcast[[FaceFrame]] = Broadcast(name="face")
        self._timer: PerformanceTimer = PerformanceTimer(name="Face Detection", sample_count=200, report_interval=100, color='magenta', omit_init=10)

    @property
    def is_ready(self) -> bool:
        return self.runner.is_ready

    def start(self) -> None:
        self.runner.start()

    def wait_ready(self) -> None:
        self.runner.wait_ready()

    def stop(self) -> None:
        self.runner.stop()

    def add_face_callback(self, callback: FaceFrameCallback) -> None:
        self._callbacks.add_callback(callback)

    def remove_face_callback(self, callback: FaceFrameCallback) -> None:
        self._callbacks.remove_callback(callback)

    def update(self, now: float) -> None:
        """The faces' readout at `now`, each camera's against the rate of its images, on the app's tick."""
        update_readout(self._meters, now, [images.get_rate_average(now) for images in self._images])

    def submit(self, image: GpuImage) -> None:
        """An uploaded image to look at; the newest per camera is kept."""
        self._images[image.cam_id].processed(time.perf_counter())
        self.runner.put(image.cam_id, image)

    def process(self, items: dict[int, GpuImage]) -> None:
        frames: list[FaceFrame] = [self.detect(image) for image in items.values()]
        now: float = time.perf_counter()
        for frame in frames:
            self._meters[frame.cam_id].add(now, frame.timestamp)
            self._callbacks(frame)

    def drop(self, key: int, item: GpuImage) -> None:
        """A dropped image: its frame, without faces."""
        height, width = int(item.image.shape[1]), int(item.image.shape[2])
        self._callbacks(FaceFrame(cam_id=item.cam_id, timestamp=item.timestamp, width=width, height=height, faces=(), image=item))

    def setup(self, stream: torch.cuda.Stream) -> None:
        self._stream = stream
        self._detection.setup(self._stream)
        self._landmarks.setup(self._stream)
        with torch.cuda.stream(self._stream):
            warm_up: torch.Tensor = torch.zeros((1, 3, self.card.detection.height, self.card.detection.width), dtype=torch.float32, device='cuda')
            warm_up_landmarks: torch.Tensor = torch.zeros((self.landmarks_max_batch, 3, self.card.landmarks.height, self.card.landmarks.width),
                                                          dtype=torch.float32, device='cuda')
        self._infer(self._detection, warm_up)
        self._infer(self._landmarks, warm_up_landmarks)     # at their largest batch, so no kernel is made while running
        logger.info("Face detector: %s and %s ready (%s)", self.card.detection.name, self.card.landmarks.name, self.runner.settings.runtime.name)

    def detect(self, image: GpuImage) -> FaceFrame:
        """The faces of one uploaded image, on this thread (or a caller's, before `start`, for a test)."""
        if self._stream is None:
            self.runner.prepare()
        assert self._stream is not None
        start: float = time.perf_counter()
        height, width = int(image.image.shape[1]), int(image.image.shape[2])
        with torch.cuda.stream(self._stream):
            self._stream.wait_event(image.ready)
            image.image.record_stream(self._stream)     # read here: not reused before this stream has run
            pixels: torch.Tensor = image.image.unsqueeze(0).float() * 255.0      # RGB, 0 to 255, as the models take it
            scale: float = self.card.detection.width / max(height, width)
            fitted: torch.Tensor = F.interpolate(pixels, size=(int(height * scale), int(width * scale)), mode='bilinear', align_corners=False)
            detection_input: torch.Tensor = torch.zeros((1, 3, self.card.detection.height, self.card.detection.width), dtype=torch.float32, device='cuda')
            detection_input[:, :, :fitted.shape[2], :fitted.shape[3]] = fitted
            detection_input = (detection_input - INPUT_MEAN) / INPUT_STD
        found = decode(self._infer(self._detection, detection_input), self.card.detection.width, scale, self.settings.threshold)

        faces: list[Face] = []
        if found:
            poses = [head_pose(keypoints, self.settings.pitch_zero) for _, _, keypoints in found]
            # the landmarks of the best-scored faces, up to their largest batch; the rest go on without (NaN)
            measured: int = min(len(found), self.landmarks_max_batch)
            self._landmarks_warning.add(len(found) - measured)
            matrices: list[np.ndarray] = [landmark_matrix(box, pose.roll, self.card.landmarks.width) for (box, _, _), pose in zip(found[:measured], poses)]
            landmarks: list[np.ndarray] = self._landmark_points(pixels, matrices, width, height)
            landmarks += [np.full((LANDMARK_COUNT, 2), np.nan)] * (len(found) - measured)
            for (box, score, keypoints), pose, points in zip(found, poses, landmarks):
                faces.append(Face(bbox=box, score=score, keypoints=keypoints, landmarks=points, pose=pose,
                                  eyes=eye_openness(points, pose.roll), eye_distance=eye_distance(keypoints) / float(width)))
        self._timer.add_time((time.perf_counter() - start) * 1000.0, report=self.runner.settings.verbose)
        return FaceFrame(cam_id=image.cam_id, timestamp=image.timestamp, width=width, height=height, faces=tuple(faces), image=image)

    def _landmark_points(self, pixels: torch.Tensor, matrices: list[np.ndarray], width: int, height: int) -> list[np.ndarray]:
        """The 106 landmarks of each face, in the image's pixels: its crop cut on the GPU through the inverse of its
        matrix (a pixel center in the crop looks up where it came from, as `cv2.warpAffine` does), all faces as one
        batch."""
        assert self._stream is not None
        size: int = self.card.landmarks.width
        inverses: list[np.ndarray] = [cv2.invertAffineTransform(matrix) for matrix in matrices]
        with torch.cuda.stream(self._stream):
            ys, xs = torch.meshgrid(torch.arange(size, device='cuda', dtype=torch.float32),
                                    torch.arange(size, device='cuda', dtype=torch.float32), indexing='ij')
            target: torch.Tensor = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1).reshape(-1, 3)        # crop pixels
            inverse: torch.Tensor = torch.from_numpy(np.stack(inverses)).to(device='cuda', dtype=torch.float32)     # N x 2 x 3
            source: torch.Tensor = torch.einsum('nij,pj->npi', inverse, target)                              # image pixels
            grid: torch.Tensor = torch.stack(((2.0 * source[..., 0] + 1.0) / width - 1.0,
                                              (2.0 * source[..., 1] + 1.0) / height - 1.0), dim=-1).reshape(-1, size, size, 2)
            crops: torch.Tensor = F.grid_sample(pixels.expand(len(matrices), -1, -1, -1), grid, mode='bilinear',
                                                padding_mode='zeros', align_corners=False)
        predictions: np.ndarray = self._infer(self._landmarks, crops)[0]
        points: list[np.ndarray] = []
        for prediction, inverse_matrix in zip(predictions, inverses):
            crop_points: np.ndarray = (prediction.reshape((-1, 2)) + 1.0) * (size // 2)
            points.append(cv2.transform(crop_points[None, :, :].astype(np.float64), inverse_matrix)[0])
        return points

    def _infer(self, engine: Engine, batch: torch.Tensor) -> list[np.ndarray]:
        """A model's outputs, in its order, back on the CPU, for a float32 batch on this detector's stream."""
        assert self._stream is not None
        name: str = engine.input_names[0]
        with torch.cuda.stream(self._stream):
            outputs: dict[str, torch.Tensor] = engine.run({name: batch.to(engine.dtype(name))})
            on_cpu: list[torch.Tensor] = [outputs[output].float().cpu() for output in engine.output_names]    # waits for the stream
        return [output.numpy() for output in on_cpu]
