"""The crops an OAK4 pose model is calibrated on (`scripts/oak4_compile.py`), cut from recordings as the PC's crop step cuts them.

    .venv/Scripts/python scripts/oak4_crops.py --output <folder> --clip FILE FIRST END STEP [--clip ...]

Every STEPth frame of each clip from FIRST to END goes to the detector, and each player found becomes one crop at each
model's size, an RGB picture in `<folder>/l` and `<folder>/m`. Needs CUDA.
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.inference import CropExtractor  # noqa: E402
from modules.utils import Rect  # noqa: E402
from scripts.oak4_compile import ORIGINALS  # noqa: E402

logger = logging.getLogger(__name__)

DETECTOR: str = 'yolov8n_coco_640x512.onnx'
DETECTOR_SIZE: tuple[int, int] = (640, 512)
FRAME: tuple[int, int] = (992, 800)     # the delivered frame, width and height
CONFIDENCE: float = 0.5                 # a box's
OVERLAP: float = 0.5                    # of two boxes of one player
PADDING: float = 1.25                   # the crop is the box times this


def player_boxes(detector: onnxruntime.InferenceSession, image: np.ndarray) -> list[Rect]:
    """The players' boxes in a BGR frame, normalized."""
    width, height = DETECTOR_SIZE
    pixels: np.ndarray = cv2.resize(image, DETECTOR_SIZE)[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    output: np.ndarray = np.asarray(detector.run(None, {detector.get_inputs()[0].name: pixels})[0])[0]
    rows: np.ndarray = output.T[output[4] > CONFIDENCE]
    corners: np.ndarray = np.column_stack((rows[:, 0] - rows[:, 2] / 2, rows[:, 1] - rows[:, 3] / 2, rows[:, 2], rows[:, 3]))
    kept = cv2.dnn.NMSBoxes(corners.tolist(), rows[:, 4].tolist(), CONFIDENCE, OVERLAP)
    return [Rect(corners[i, 0] / width, corners[i, 1] / height, corners[i, 2] / width, corners[i, 3] / height)
            for i in np.asarray(kept, int).reshape(-1)]


def write_crops(detector: onnxruntime.InferenceSession, clip: Path, frames: range, output: Path, first: int) -> int:
    """Writes the crops of a clip's frames, numbered from `first`, and returns the next number."""
    capture = cv2.VideoCapture(str(clip))
    number: int = first
    for index in frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        read, image = capture.read()
        if not read:
            break
        if image.shape[1::-1] != FRAME:
            image = cv2.resize(image, FRAME, interpolation=cv2.INTER_AREA)
        rgb = torch.from_numpy(image[:, :, ::-1].copy()).cuda().permute(2, 0, 1).half() / 255
        for box in player_boxes(detector, image):
            for size, original in ORIGINALS.items():
                width, height = original.width, original.height
                roi = CropExtractor._roi(width, height, box.zoom(PADDING), *FRAME)
                crop = CropExtractor._crop(width, height, rgb, roi)
                picture: np.ndarray = (crop.float().clamp(0, 1) * 255).round().byte().cpu().numpy().transpose(1, 2, 0)
                cv2.imwrite(str(output / size / f'{number:04d}.png'), picture[:, :, ::-1])
            number += 1
    logger.info(f'{clip}: {number - first} crops')
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cut the crops an OAK4 pose model is calibrated on from recordings")
    parser.add_argument('--models', default='data/models', help='the folder of the detector')
    parser.add_argument('--output', required=True, help='the folder the crops are written to')
    parser.add_argument('--clip', nargs=4, action='append', required=True, metavar=('FILE', 'FIRST', 'END', 'STEP'))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    output = Path(args.output)
    for size in ORIGINALS:
        (output / size).mkdir(parents=True, exist_ok=True)
    detector = onnxruntime.InferenceSession(str(Path(args.models) / DETECTOR), providers=['CPUExecutionProvider'])
    number: int = 0
    for file, first, end, step in args.clip:
        number = write_crops(detector, Path(file), range(int(first), int(end), int(step)), output, number)
    logger.info(f'{number} crops at each size in {output}')
    return 0 if number else 1


if __name__ == '__main__':
    sys.exit(main())
