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

from modules.perception import crop, CropExtractor, PoseDetectorSettings  # noqa: E402
from modules.pose import BBox, Frame, FrameDict  # noqa: E402
from modules.utils import Rect  # noqa: E402
from scripts.oak4_compile import ORIGINALS  # noqa: E402

logger = logging.getLogger(__name__)

DETECTOR: str = 'yolov8n_coco_640x512.onnx'
FRAME: tuple[int, int] = (992, 800)     # the delivered frame, width and height
CONFIDENCE: float = 0.5                 # a box's
OVERLAP: float = 0.5                    # of two boxes of one player
PADDING: float = 0.25                   # the crop is the box times 1 + this
MAX_PLAYERS: int = 16


def player_boxes(detector: onnxruntime.InferenceSession, image: np.ndarray) -> list[Rect]:
    """The players' boxes in a BGR frame, normalized; the detector's input size read off its model (N, C, H, W)."""
    height, width = (int(side) for side in detector.get_inputs()[0].shape[2:])
    pixels: np.ndarray = cv2.resize(image, (width, height))[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    output: np.ndarray = np.asarray(detector.run(None, {detector.get_inputs()[0].name: pixels})[0])[0]
    rows: np.ndarray = output.T[output[4] > CONFIDENCE]
    corners: np.ndarray = np.column_stack((rows[:, 0] - rows[:, 2] / 2, rows[:, 1] - rows[:, 3] / 2, rows[:, 2], rows[:, 3]))
    kept = cv2.dnn.NMSBoxes(corners.tolist(), rows[:, 4].tolist(), CONFIDENCE, OVERLAP)
    return [Rect(corners[i, 0] / width, corners[i, 1] / height, corners[i, 2] / width, corners[i, 3] / height)
            for i in np.asarray(kept, int).reshape(-1)]


def write_crops(detector: onnxruntime.InferenceSession, extractor: CropExtractor, clip: Path, frames: range, first: int) -> int:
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
        poses: FrameDict = {number + i: Frame(track_id=number + i, cam_id=0, timestamp=0.0, features={BBox: BBox.from_rect(box)})
                            for i, box in enumerate(player_boxes(detector, image))}
        ready = torch.cuda.Event()
        ready.record()
        extractor.process(poses, ({0: rgb}, {0: 0.0}, ready))
        number += len(poses)
    logger.info(f'{clip}: {number - first} crops')
    return number


def crop_step(output: Path) -> CropExtractor:
    """The crop step at each model's size, whose crops are written to the size's folder under their player's id."""
    settings: dict[str, PoseDetectorSettings] = {
        size: PoseDetectorSettings(padding=PADDING) for size in ORIGINALS}
    extractor = CropExtractor(*((settings[size], original.width, original.height, None) for size, original in ORIGINALS.items()), max_players=MAX_PLAYERS)

    def writer(folder: Path) -> crop.SetCallback:
        def write(_: FrameDict | None, images: crop.CropImageDict, _timestamps: dict[int, float]) -> None:
            for track_id, image in images.items():
                if image.crop is not None:
                    picture: np.ndarray = (image.crop.float().clamp(0, 1) * 255).round().byte().cpu().numpy().transpose(1, 2, 0)
                    cv2.imwrite(str(folder / f'{track_id:04d}.png'), picture[:, :, ::-1])
        return write

    for size in ORIGINALS:
        extractor.add_finished_set_callback(writer(output / size), settings[size])
    return extractor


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
    extractor = crop_step(output)
    number: int = 0
    for file, first, end, step in args.clip:
        number = write_crops(detector, extractor, Path(file), range(int(first), int(end), int(step)), number)
    logger.info(f'{number} crops at each size in {output}')
    return 0 if number else 1


if __name__ == '__main__':
    sys.exit(main())
