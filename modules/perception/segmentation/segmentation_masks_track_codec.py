"""SegmentationMasksTrackCodec: the segmentation's masks of one camera's image (`Masks`) as two tracks of a recording,
both following the capture: `segmentation_masks`, a gray picture of `tiles` tiles at the crop size side by side, each
a player's alpha × 255, lossy at `MASK_QUALITY`; and `segmentation_boxes`, a line of a row per player in its tile's
order: the tile, its `track_id` and the box its crop was cut at, in pixels of the straight image. Played back as the
segmentation's masks, each uploaded to the GPU."""

import time
from typing import Any

import numpy as np
import torch

from modules.recording import Capture, CaptureRole, LineSample, Picture, Row, Sample, TrackHeader, line_header, \
    picture_header, read_float, read_int
from modules.utils import Rect
from modules.video import Fidelity, PixelFormat

from ..perception_frame import Masks
from .image import Image, ImageDict

SEGMENTATION_MASKS_TRACK: str = 'segmentation_masks'
SEGMENTATION_BOXES_TRACK: str = 'segmentation_boxes'

MASK_QUALITY: int = 10          # the masks' constant quality, `-q:v`: the edge's error 0.5 of 255 (RECORDING.md)
BOX_COLUMNS: tuple[str, ...] = ('box_x_px', 'box_y_px', 'box_width_px', 'box_height_px')
SEGMENTATION_BOX_COLUMNS: tuple[str, ...] = ('tile', 'track_id', *BOX_COLUMNS)
BOX_DECIMALS: int = 2


class SegmentationMasksTrackCodec:
    """See the module docstring. `tiles`: the most players one camera holds; `tile_size` (width, height): the crop
    size, the masks'; `image_sizes` (width, height) by camera: the straight image each camera's crops are cut from.

    Every masks message fills the whole picture, nobody's all zero, as a picture track without a picture yet drops
    its capture. A message not run (`masks` None) records no rows: its line is recorded as not come. Nobody: a line
    without rows. A player whose mask was dropped, or who has no box: its row without a box, its tile zero. A player
    past `tiles` is left out. The mask comes to the CPU in `encode`, on the recorder's thread."""

    def __init__(self, tiles: int, tile_size: tuple[int, int], image_sizes: list[tuple[int, int]]) -> None:
        self.tiles: int = tiles
        self.tile_size: tuple[int, int] = tile_size
        self.image_sizes: list[tuple[int, int]] = image_sizes
        self._headers: list[TrackHeader] = [
            picture_header(SEGMENTATION_MASKS_TRACK, CaptureRole.FOLLOWS, PixelFormat.GRAY, Fidelity.LOSSY, MASK_QUALITY),
            line_header(SEGMENTATION_BOXES_TRACK, CaptureRole.FOLLOWS, SEGMENTATION_BOX_COLUMNS)]
        self._stream: torch.cuda.Stream | None = None      # the upload's, made at the first decode

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [(SEGMENTATION_MASKS_TRACK, SEGMENTATION_BOXES_TRACK)]

    def samples(self, item: Masks) -> list[Sample]:
        width, height = self.tile_size
        return [Sample(item.cam_id, item.timestamp, time.perf_counter(), (SEGMENTATION_MASKS_TRACK, SEGMENTATION_BOXES_TRACK),
                       item, width * self.tiles * height)]

    def encode(self, sample: Sample) -> dict[str, Picture | list[Row]]:
        masks: Masks = sample.item
        width, height = self.tile_size
        picture: np.ndarray = np.zeros((height, width * self.tiles), np.uint8)
        if masks.masks is None:
            return {SEGMENTATION_MASKS_TRACK: Picture(picture)}
        image_width, image_height = self.image_sizes[masks.cam_id]
        rows: list[Row] = []
        for tile, track_id in enumerate(sorted(masks.masks)[:self.tiles]):
            found: Image = masks.masks[track_id]
            row: Row = {'tile': tile, 'track_id': track_id}
            if found.mask is not None and found.box is not None:
                if tuple(found.mask.shape) != (height, width):
                    raise ValueError(f'camera {masks.cam_id}: a mask of {tuple(found.mask.shape)}, not the crop size {(height, width)}')
                found.mask.record_stream(torch.cuda.current_stream())     # read here: not reused before this stream has run
                picture[:, tile * width:(tile + 1) * width] = (found.mask * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
                box: Rect = found.box
                row |= dict(zip(BOX_COLUMNS, np.round([box.x * image_width, box.y * image_height, box.width * image_width,
                                                        box.height * image_height], BOX_DECIMALS).tolist()))
            rows.append(row)
        return {SEGMENTATION_MASKS_TRACK: Picture(picture), SEGMENTATION_BOXES_TRACK: rows}

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]:
        width, height = self.tile_size
        image_width, image_height = self.image_sizes[sample.cam_id]
        return {SEGMENTATION_MASKS_TRACK: {'tiles': self.tiles, 'tile_width': width, 'tile_height': height, 'alpha_scale': 255},
                SEGMENTATION_BOXES_TRACK: {'box': 'pixels of the straight image', 'image_width': image_width,
                                           'image_height': image_height}}

    def decode(self, capture: Capture) -> list[Masks]:
        """The capture's masks, stamped with the capture, each uploaded to the GPU and written before it is handed on,
        its box back on the image (0 to 1) by the recorded image size; the masks None where the segmentation did not
        run; none where nothing came."""
        sample: LineSample | None = capture.lines.get(SEGMENTATION_BOXES_TRACK)
        picture: Picture | None = capture.pictures.get(SEGMENTATION_MASKS_TRACK)
        if sample is None:
            return [] if picture is None else [Masks(capture.cam_id, capture.timestamp, None)]
        boxes: dict[str, Any] = capture.headers[SEGMENTATION_BOXES_TRACK].info if SEGMENTATION_BOXES_TRACK in capture.headers else {}
        masks: dict[str, Any] = capture.headers[SEGMENTATION_MASKS_TRACK].info if SEGMENTATION_MASKS_TRACK in capture.headers else {}
        fallback: tuple[int, int] = self.image_sizes[capture.cam_id]
        image_width: float = float(boxes.get('image_width', fallback[0]))
        image_height: float = float(boxes.get('image_height', fallback[1]))
        width: int = int(masks.get('tile_width', self.tile_size[0]))
        found: ImageDict = {}
        for row in sample.rows:
            track_id: int = read_int(row['track_id'])
            values: list[float] = [read_float(row.get(column)) for column in BOX_COLUMNS]
            if picture is None or any(np.isnan(values)):
                found[track_id] = Image(mask=None, foreground=None, timestamp=capture.timestamp)
                continue
            tile: int = read_int(row['tile'])
            alpha: np.ndarray = picture.image[:, tile * width:(tile + 1) * width]
            box = Rect(values[0] / image_width, values[1] / image_height, values[2] / image_width, values[3] / image_height)
            found[track_id] = Image(mask=self._upload(alpha), foreground=None, timestamp=capture.timestamp, box=box)
        return [Masks(capture.cam_id, capture.timestamp, found)]

    def _upload(self, alpha: np.ndarray) -> torch.Tensor:
        """A tile's alpha × 255 on the GPU as float16 0 to 1, written before it is returned."""
        if self._stream is None:
            self._stream = torch.cuda.Stream()
        with torch.cuda.stream(self._stream):
            mask: torch.Tensor = torch.from_numpy(np.ascontiguousarray(alpha)).to('cuda', non_blocking=False).to(torch.float16) / 255.0
        self._stream.synchronize()
        return mask
