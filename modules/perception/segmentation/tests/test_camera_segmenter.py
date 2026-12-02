"""The camera's masks: their join with the crops, in order, a missing mask counted and handed on as None; a player's
mask cut at the crop's box and filtered; the guided filter keeps a mask that follows the picture."""

import unittest

import numpy as np
import torch

from modules.camera import CameraMasks, NO_SLOT
from modules.perception import crop
from modules.perception.segmentation import CameraSegmenter, CameraSegmenterSettings
from modules.perception.segmentation.camera_segmenter import box_theta, item_key, MaskGraph, player_mask
from modules.perception.segmentation.guided_filter import guided_filter
from modules.perception.segmentation.mask_join import MaskJoin
from modules.pose import Frame
from modules.utils import Rect


def batch(*captures: float) -> tuple[dict[int, Frame], crop.CropImageDict]:
    """One player a capture of camera 0."""
    return {i: Frame(i, 0, timestamp) for i, timestamp in enumerate(captures)}, {}


def masks(timestamp: float, cam_id: int = 0) -> CameraMasks:
    return CameraMasks(cam_id, timestamp, None, frozenset(), straightened=True)


class MaskJoinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.missing: list[int] = []
        self.join = MaskJoin(keep=2, on_missing=self.missing.append)

    def test_a_batch_waits_for_its_masks(self) -> None:
        self.assertEqual(self.join.put_batch(*batch(1.0)), [])
        out = self.join.put_masks(masks(1.0))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][2][0].timestamp, 1.0)

    def test_masks_before_their_crops_are_kept(self) -> None:
        self.join.put_masks(masks(1.0))
        self.assertEqual(self.join.put_batch(*batch(1.0))[0][2][0].timestamp, 1.0)

    def test_a_newer_mask_means_the_batch_s_never_comes(self) -> None:
        self.join.put_batch(*batch(1.0))
        out = self.join.put_masks(masks(2.0))
        self.assertIsNone(out[0][2][0])
        self.assertEqual(self.missing, [1])

    def test_the_batches_go_out_in_order(self) -> None:
        self.join.put_batch(*batch(1.0))
        self.assertEqual(self.join.put_batch(*batch(2.0)), [])
        self.join.put_masks(masks(2.0))     # the first's is missing, the second's in: both go, the first first
        self.assertEqual(self.missing, [1])

    def test_past_keep_the_oldest_goes_without(self) -> None:
        self.join.put_batch(*batch(1.0))
        self.join.put_batch(*batch(2.0))
        out = self.join.put_batch(*batch(3.0))
        self.assertEqual([poses[0].timestamp for poses, _, _ in out], [1.0])
        self.assertEqual(self.missing, [1])

    def test_a_batch_without_players_goes_at_once(self) -> None:
        self.assertEqual(len(self.join.put_batch({}, {})), 1)


class InboxTest(unittest.TestCase):
    def test_masks_wait_per_camera_and_batches_together(self) -> None:
        self.assertEqual(item_key(masks(1.0, cam_id=0)), item_key(masks(2.0, cam_id=0)))
        self.assertNotEqual(item_key(masks(1.0, cam_id=0)), item_key(masks(1.0, cam_id=1)))
        self.assertNotEqual(item_key(masks(1.0, cam_id=0)), item_key(batch(1.0)))
        self.assertEqual(item_key(batch(1.0)), item_key(batch(2.0)))

    @unittest.skipUnless(torch.cuda.is_available(), 'a CUDA device')
    def test_a_dropped_batch_goes_on_in_its_place_without_masks(self) -> None:
        segmenter = CameraSegmenter(CameraSegmenterSettings(), (90, 120), (200, 160))
        segmenter._stream = torch.cuda.Stream()
        out: list[tuple[float, object]] = []
        segmenter.add_segmentation_callback(lambda poses, images: out.append((poses[0].timestamp, images[0].mask)))
        segmenter._run(batch(1.0))
        segmenter._dropped(batch(2.0))
        segmenter._run(masks(1.0))
        self.assertEqual([timestamp for timestamp, _ in out], [1.0])
        segmenter._run(masks(2.0))
        self.assertEqual(out, [(1.0, None), (2.0, None)])


class PlayerMaskTest(unittest.TestCase):
    """The picture's edges where the player's are, so the filter keeps them."""
    def test_the_player_is_cut_at_the_box_and_only_its_slot_counts(self) -> None:
        slots = torch.full((160, 200), NO_SLOT, dtype=torch.uint8)
        slots[:, 100:] = 1              # player 1 on the right half
        slots[:, :40] = 2               # another on the left edge
        picture = torch.zeros((3, 160, 120))
        picture[:, :, 60:] = 1.0
        mask = player_mask(slots, torch.tensor(1, dtype=torch.uint8), box_theta(Rect(0.25, 0.0, 0.5, 1.0)), picture, 8, 1e-3).float()
        self.assertEqual(tuple(mask.shape), (160, 120))
        self.assertGreater(mask[:, 64:].mean().item(), 0.95)
        self.assertLess(mask[:, :56].mean().item(), 0.05)

    def test_a_box_beyond_the_image_is_empty_there(self) -> None:
        slots = torch.full((160, 200), 1, dtype=torch.uint8)
        picture = torch.zeros((3, 160, 80))
        picture[:, :, :40] = 1.0
        mask = player_mask(slots, torch.tensor(1, dtype=torch.uint8), box_theta(Rect(0.75, 0.0, 0.5, 1.0)), picture, 8, 1e-3).float()
        self.assertGreater(mask[:, :36].mean().item(), 0.95)
        self.assertLess(mask[:, 44:].mean().item(), 0.05)


class MaskGraphTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'a CUDA device')
    def test_the_graph_gives_the_eager_mask_for_each_input(self) -> None:
        stream = torch.cuda.Stream()
        slots = torch.full((160, 200), NO_SLOT, dtype=torch.uint8, device='cuda')
        slots[:, 100:] = 1
        slots[:, :40] = 2
        picture = torch.rand((3, 160, 120), device='cuda').half()
        graph = MaskGraph((160, 200), (3, 160, 120), 8, 1e-3, stream)
        for track_id, box in ((1, Rect(0.25, 0.0, 0.5, 1.0)), (2, Rect(0.0, 0.1, 0.4, 0.8))):
            with torch.cuda.stream(stream):
                out = graph.run(slots, track_id, box_theta(box).cuda(), picture)
                eager = player_mask(slots, torch.tensor(track_id, dtype=torch.uint8, device='cuda'), box_theta(box).cuda(),
                                    picture, 8, 1e-3)
            stream.synchronize()
            torch.testing.assert_close(out, eager)


class GuidedFilterTest(unittest.TestCase):
    def test_an_edge_on_the_picture_s_stays_sharp(self) -> None:
        guide = torch.zeros((1, 3, 64, 64))
        guide[:, :, :, 32:] = 1.0
        mask = (guide[:, :1] > 0.5).float()
        out = guided_filter(guide, mask, 8, 1e-3, 4)
        np.testing.assert_allclose(out[0, 0, :, :28].numpy(), 0.0, atol=0.05)
        np.testing.assert_allclose(out[0, 0, :, 36:].numpy(), 1.0, atol=0.05)

    def test_a_mask_edge_off_the_picture_s_moves_onto_it(self) -> None:
        guide = torch.zeros((1, 3, 64, 64))
        guide[:, :, :, 32:] = 1.0
        mask = torch.zeros((1, 1, 64, 64))
        mask[:, :, :, 30:] = 1.0        # two pixels off the picture's edge
        out = guided_filter(guide, mask, 8, 1e-3, 1)
        self.assertLess(out[0, 0, 20:44, 30].mean().item(), 0.5)


if __name__ == '__main__':
    unittest.main()
