"""`SegmentationMasksTrackCodec`: one camera's segmentation masks through its encode, a picture of tiles and a line of
boxes, the line written to a chunk's files and read back as a recording keeps it (CSV), and through its decode as the
segmentation's masks on the GPU: a player's mask and box, nobody, a set not run and a dropped mask."""

import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from modules.perception import Masks, segmentation
from modules.perception.segmentation import SEGMENTATION_BOXES_TRACK, SEGMENTATION_MASKS_TRACK, SegmentationMasksTrackCodec
from modules.recording import Capture, ChunkFiles, ChunkWriter, LineSample, Picture, SourceFrame, TrackHeader, read_captures, \
    read_line_track
from modules.utils import Rect

TILE: tuple[int, int] = (6, 8)              # width, height
IMAGE: tuple[int, int] = (200, 100)
BOX: Rect = Rect(0.25, 0.1, 0.5, 0.8)


def codec(tiles: int = 1) -> SegmentationMasksTrackCodec:
    return SegmentationMasksTrackCodec(tiles, TILE, [IMAGE, IMAGE])


def alpha() -> torch.Tensor:
    mask = torch.zeros((TILE[1], TILE[0]), dtype=torch.float16, device='cuda')
    mask[2:6, 1:5] = 1.0
    mask[2, 1] = 0.5
    return mask


def masks(found: dict[int, segmentation.Image] | None, cam_id: int = 0, timestamp: float = 2.0) -> Masks:
    return Masks(cam_id, timestamp, found)


def played(codec: SegmentationMasksTrackCodec, item: Masks, played_at: float) -> Capture:
    """The item through the codec as the recorder writes it: the picture as encoded, the line written to a chunk's
    files only where encode gave rows, and read back, with the headers' info; played at `played_at`."""
    [sample] = codec.samples(item)
    encoded: dict[str, Any] = codec.encode(sample)
    infos = codec.info(sample)
    lines = {name: rows for name, rows in encoded.items() if isinstance(rows, list)}
    pictures = {name: picture for name, picture in encoded.items() if isinstance(picture, Picture)}
    with tempfile.TemporaryDirectory() as folder:
        files = ChunkFiles(Path(folder), item.cam_id, 0)
        writer = ChunkWriter(files, 60.0, codec.headers)
        writer.write(sample.timestamp, lines, {name: 0.01 for name in [*lines, *pictures]}, infos)
        writer.close()
        [line] = read_captures(files).lines
        track = read_line_track(files, codec.headers[1])
        assert track is not None
        played_sample: LineSample | None = track.sample(line)
    headers: dict[str, TrackHeader] = {header.name: header.with_info(infos[header.name]) for header in codec.headers}
    return Capture(item.cam_id, played_at, SourceFrame(0, 0), pictures, {},
                   {SEGMENTATION_BOXES_TRACK: played_sample} if played_sample is not None else {}, headers)


class HeadersTest(unittest.TestCase):
    def test_a_gray_picture_and_a_line_both_follow_the_capture(self) -> None:
        masks_header, boxes_header = codec().headers
        self.assertEqual((masks_header.name, boxes_header.name), (SEGMENTATION_MASKS_TRACK, SEGMENTATION_BOXES_TRACK))
        self.assertEqual(masks_header.quality, segmentation.MASK_QUALITY)
        self.assertEqual(boxes_header.columns, ('tile', 'track_id', 'box_x_px', 'box_y_px', 'box_width_px', 'box_height_px'))


@unittest.skipUnless(torch.cuda.is_available(), 'no CUDA')
class RoundTripTest(unittest.TestCase):
    def test_a_player_s_mask_and_box_come_back_on_the_gpu_stamped_with_the_capture(self) -> None:
        mask = alpha()
        [back] = codec().decode(played(codec(), masks({2: segmentation.Image(mask, None, 2.0, box=BOX)}), 50.0))
        self.assertEqual((back.cam_id, back.timestamp), (0, 50.0))
        assert back.masks is not None
        found = back.masks[2]
        assert found.mask is not None and found.box is not None
        self.assertEqual((found.mask.device.type, found.mask.dtype, found.timestamp), ('cuda', torch.float16, 50.0))
        np.testing.assert_allclose(found.mask.cpu().float().numpy(), mask.cpu().float().numpy(), atol=1 / 255)
        np.testing.assert_allclose([found.box.x, found.box.y, found.box.width, found.box.height], [BOX.x, BOX.y, BOX.width, BOX.height])

    def test_the_box_is_recorded_in_pixels_of_the_image(self) -> None:
        item = masks({2: segmentation.Image(alpha(), None, 2.0, box=BOX)})
        [sample] = codec().samples(item)
        [row] = codec().encode(sample)[SEGMENTATION_BOXES_TRACK]
        self.assertEqual(row, {'tile': 0, 'track_id': 2, 'box_x_px': 50.0, 'box_y_px': 10.0, 'box_width_px': 100.0, 'box_height_px': 80.0})
        self.assertEqual(codec().info(sample)[SEGMENTATION_BOXES_TRACK]['image_width'], IMAGE[0])

    def test_players_take_their_tiles_in_track_id_order(self) -> None:
        item = masks({5: segmentation.Image(alpha(), None, 2.0, box=BOX),
                      1: segmentation.Image(torch.ones((TILE[1], TILE[0]), dtype=torch.float16, device='cuda'), None, 2.0, box=BOX)})
        [sample] = codec(2).samples(item)
        encoded = codec(2).encode(sample)
        picture = encoded[SEGMENTATION_MASKS_TRACK]
        assert isinstance(picture, Picture)
        self.assertEqual(picture.image.shape, (TILE[1], 2 * TILE[0]))
        self.assertTrue((picture.image[:, :TILE[0]] == 255).all())
        self.assertEqual([row['track_id'] for row in encoded[SEGMENTATION_BOXES_TRACK]], [1, 5])

    def test_nobody_is_a_whole_zero_picture_and_no_rows(self) -> None:
        item = masks({})
        [sample] = codec().samples(item)
        encoded = codec().encode(sample)
        picture = encoded[SEGMENTATION_MASKS_TRACK]
        assert isinstance(picture, Picture)
        self.assertEqual((picture.image.shape, int(picture.image.max())), ((TILE[1], TILE[0]), 0))
        self.assertEqual(encoded[SEGMENTATION_BOXES_TRACK], [])
        [back] = codec().decode(played(codec(), item, 3.0))
        self.assertEqual(back.masks, {})

    def test_a_set_not_run_records_its_picture_and_its_line_as_not_come(self) -> None:
        item = masks(None)
        [sample] = codec().samples(item)
        encoded = codec().encode(sample)
        self.assertIn(SEGMENTATION_MASKS_TRACK, encoded)
        self.assertNotIn(SEGMENTATION_BOXES_TRACK, encoded)
        capture = played(codec(), item, 3.0)
        self.assertNotIn(SEGMENTATION_BOXES_TRACK, capture.lines)
        [back] = codec().decode(capture)
        self.assertIsNone(back.masks)

    def test_a_dropped_mask_comes_back_as_its_player_without_a_mask(self) -> None:
        [back] = codec().decode(played(codec(), masks({2: segmentation.Image(None, None, 2.0)}), 3.0))
        assert back.masks is not None
        self.assertIsNone(back.masks[2].mask)
        self.assertTrue(math.isfinite(back.masks[2].timestamp))

    def test_a_capture_with_nothing_plays_none(self) -> None:
        self.assertEqual(codec().decode(Capture(0, 1.0, SourceFrame(0, 0), {}, {}, {}, {})), [])

    def test_a_mask_not_at_the_crop_size_fails_its_encode(self) -> None:
        item = masks({2: segmentation.Image(torch.zeros((3, 3), dtype=torch.float16, device='cuda'), None, 2.0, box=BOX)})
        [sample] = codec().samples(item)
        with self.assertRaises(ValueError):
            codec().encode(sample)


if __name__ == '__main__':
    unittest.main()
