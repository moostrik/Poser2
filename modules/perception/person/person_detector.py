"""A YOLO person detector on the host, the perception stage's last model: the uploaded images of every camera of a
round in one batch, through ONNX Runtime or TensorRT, out as `Detection`s with boxes normalized to the frame, each
stamped with its image's capture time.

It takes the uploaded images (`GpuImage`), so a frame goes to the GPU once and nothing of it is worked
on the CPU: each image is stretched whole into the model's input on the GPU, as the device manip does, and
only the person rows come back, and with a mask model each image's mask, made on the GPU (`index_mask`). The image is straightened and mirrored, so are its boxes. A newer image of a camera
drops one still waiting, as in the other models, and its detection goes on empty in its place.

Its stream, `detections`, is metered per camera where the model ran, never where an image was dropped, against the
camera's rate over the runner's `interval`, on the app's tick; gray without the camera's rate.
"""

import logging
import time

import numpy as np
import torch
import torch.nn.functional as F

from modules.camera import StreamMeter, update_readout
from modules.utils import Broadcast, PerformanceTimer, Rect

from ..runner import Engine, ScheduledRunner, make_engine
from ..models import BoxLayout, PersonDetectorCard, PersonDetectorModel
from ..upload import GpuImage
from .decode import PERSON_ROWS, normalize, person_boxes
from .mask import index_mask
from .detection import Detection, DetectionCallback
from .settings import PersonDetectorSettings

logger = logging.getLogger(__name__)


class PersonDetector:
    """The model's steps, run by its runner (`ScheduledRunner`) on its own thread and stream. Its largest batch
    (`max_batch`) is the cameras of one set (`num_cams`)."""

    def __init__(self, model: PersonDetectorModel, settings: PersonDetectorSettings, num_cams: int,
                 requested_fps: float | None = None) -> None:
        self.settings: PersonDetectorSettings = settings
        self.requested_fps: float | None = requested_fps
        self._meters: list[StreamMeter] = [StreamMeter(settings.detections, 'detections') for _ in range(num_cams)]
        self.runner: ScheduledRunner[GpuImage] = ScheduledRunner(self, settings.runner, "PersonDetector")
        self._stream: torch.cuda.Stream | None = None
        self.max_batch: int = num_cams
        self.card: PersonDetectorCard = model.card
        self.width: int = self.card.width
        self.height: int = self.card.height
        self.layout: BoxLayout = self.card.layout
        self._engine: Engine = make_engine(settings.runner.runtime, settings.runner.model_file(self.card.name), self.max_batch)

        self._callbacks: Broadcast[[Detection]] = Broadcast(name="detection")

        self._timer: PerformanceTimer = PerformanceTimer(name="Person Detection", sample_count=1000, report_interval=100, color='magenta', omit_init=25)

    @property
    def is_ready(self) -> bool:
        return self.runner.is_ready

    def start(self) -> None:
        self.runner.start()

    def wait_ready(self) -> None:
        self.runner.wait_ready()

    def stop(self) -> None:
        self.runner.stop()

    def is_due(self, index: int) -> bool:
        return self.runner.is_due(index)

    def update(self, now: float) -> None:
        """The detections' readout at `now`, on the app's tick."""
        update_readout(self._meters, now, (self.requested_fps or 0.0) / self.settings.runner.interval)

    def add_detection_callback(self, callback: DetectionCallback) -> None:
        self._callbacks.add_callback(callback)

    def submit(self, image: GpuImage) -> None:
        """An uploaded image to look at (from the perception stage, after its crops); the newest per camera is kept."""
        self.runner.put(image.cam_id, image)

    def drop(self, key: int, item: GpuImage) -> None:
        """A dropped image: its detection, empty."""
        self._callbacks(Detection(cam_id=item.cam_id, timestamp=item.timestamp))

    def setup(self, stream: torch.cuda.Stream) -> None:
        self._stream = stream
        self._engine.setup(stream)
        with torch.cuda.stream(self._stream):
            warm_up: torch.Tensor = torch.zeros((self.max_batch, 3, self.height, self.width), dtype=torch.float32, device='cuda')
        _, masks = self._infer(warm_up)     # at its largest batch, so no kernel is made while running
        if masks is not None:
            whole: tuple[np.ndarray, np.ndarray, np.ndarray] = (np.array([[0, 0, self.width, self.height]], np.float32), np.ones(1, np.float32), np.zeros(1, np.int64))
            self._masks(masks, [whole] * self.max_batch)
        logger.info("Person detector: %s ready", self.card.name)

    def process(self, items: dict[int, GpuImage]) -> None:
        """The waiting images, one per camera, as one batch, each marked as read on this detector's stream."""
        start: float = time.perf_counter()
        cam_ids: list[int] = list(items.keys())
        batch: torch.Tensor = self._batch([items[cam_id] for cam_id in cam_ids])
        output, masks = self._infer(batch)
        confidence: float = self.settings.confidence
        overlap: float = self.settings.overlap
        found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [person_boxes(output[i], confidence, overlap, self.layout)
                                                                  for i in range(len(cam_ids))]
        images: list[np.ndarray | None] = self._masks(masks, found) if masks is not None else [None] * len(cam_ids)
        detections: list[Detection] = []
        for i, cam_id in enumerate(cam_ids):
            boxes, scores, _ = found[i]
            rects: np.ndarray = normalize(boxes, self.width, self.height)
            detections.append(Detection(cam_id=cam_id, timestamp=items[cam_id].timestamp, boxes=[Rect(*map(float, r)) for r in rects],
                                        scores=[float(s) for s in scores], mask=images[i]))
        end: float = time.perf_counter()
        self._timer.add_time((end - start) * 1000.0, report=self.runner.settings.verbose)
        for detection in detections:
            self._meters[detection.cam_id].add(end, detection.timestamp)
            self._callbacks(detection)

    def _batch(self, images: list[GpuImage]) -> torch.Tensor:
        """The images stretched to the model's size, (N, 3, height, width) float32 RGB in [0, 1], on this
        detector's stream once each image's upload is written."""
        assert self._stream is not None
        with torch.cuda.stream(self._stream):
            resized: list[torch.Tensor] = []
            for image in images:
                self._stream.wait_event(image.ready)
                image.image.record_stream(self._stream)     # read here: not reused before this stream has run
                resized.append(F.interpolate(image.image.unsqueeze(0).float(), size=(self.height, self.width),
                                             mode='bilinear', align_corners=False)[0])
            return torch.stack(resized)

    def _infer(self, batch: torch.Tensor) -> tuple[np.ndarray, tuple[torch.Tensor, torch.Tensor] | None]:
        """The person rows (N, `PERSON_ROWS`, candidates) of an RGB batch (N, 3, height, width) in [0, 1] on this
        detector's stream; only those rows come back to the CPU. With masks also the candidates' mask coefficients
        (N, 32, candidates) and the prototypes (N, 32, h, w), left on the GPU."""
        assert self._stream is not None
        name: str = self._engine.input_names[0]
        with torch.cuda.stream(self._stream):
            outputs: dict[str, torch.Tensor] = self._engine.run({name: batch.to(self._engine.dtype(name))})
            rows: torch.Tensor = outputs[self._engine.output_names[0]][:, :PERSON_ROWS].float().cpu()      # waits for the stream
        masks = (outputs['masks'], outputs['protos']) if self.card.masks else None
        return rows.numpy(), masks

    def _masks(self, masks: tuple[torch.Tensor, torch.Tensor], found: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[np.ndarray | None]:
        """Each image's mask of its kept boxes (`index_mask`), made on this detector's stream and brought to the CPU
        together."""
        assert self._stream is not None
        coefficients, protos = masks
        with torch.cuda.stream(self._stream):
            images: list[torch.Tensor] = []
            for i, (boxes, _, candidates) in enumerate(found):
                kept: torch.Tensor = torch.from_numpy(candidates).to('cuda', non_blocking=True)
                images.append(index_mask(coefficients[i][:, kept].T, protos[i], torch.from_numpy(boxes).to('cuda', non_blocking=True),
                                         self.width, self.height))
            stacked: np.ndarray = torch.stack(images).cpu().numpy()     # waits for the stream
        return list(stacked)
