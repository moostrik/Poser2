"""index_mask: YOLO26-seg's masks of the kept boxes as one map of box indices, on the CPU."""

import unittest

import torch

from modules.perception.person import NO_BOX, index_mask


def protos(*planes: torch.Tensor) -> torch.Tensor:
    """(32, h, w) prototypes whose first planes are `planes`, the rest 0."""
    out = torch.zeros(32, *planes[0].shape)
    for i, plane in enumerate(planes):
        out[i] = plane
    return out


def picks(*rows: int) -> torch.Tensor:
    """(M, 32) coefficients, box m taking prototype rows[m] with weight 1."""
    out = torch.zeros(len(rows), 32)
    for m, row in enumerate(rows):
        out[m, row] = 1.0
    return out


class IndexMaskTest(unittest.TestCase):
    def test_a_box_shows_where_its_mask_is_positive_inside_it(self) -> None:
        everywhere = torch.ones(2, 2)
        mask = index_mask(picks(0), protos(everywhere), torch.tensor([[0.0, 0.0, 2.0, 4.0]]), width=4, height=4)
        self.assertEqual(mask.tolist(), [[0, 0, NO_BOX, NO_BOX]] * 4)       # cut at the box

    def test_a_negative_mask_shows_nothing(self) -> None:
        mask = index_mask(picks(0), protos(-torch.ones(2, 2)), torch.tensor([[0.0, 0.0, 4.0, 4.0]]), width=4, height=4)
        self.assertTrue(bool((mask == NO_BOX).all()))

    def test_where_masks_overlap_the_higher_score_shows(self) -> None:
        mask = index_mask(picks(0, 0), protos(torch.ones(2, 2)), torch.tensor([[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 4.0, 4.0]]), 4, 4)
        self.assertTrue(bool((mask == 0).all()))                           # box 0, first by score

    def test_no_boxes_is_nobody(self) -> None:
        mask = index_mask(torch.zeros(0, 32), protos(torch.ones(2, 2)), torch.zeros(0, 4), width=4, height=2)
        self.assertEqual((mask.dtype, mask.shape, bool((mask == NO_BOX).all())), (torch.uint8, (2, 4), True))


if __name__ == '__main__':
    unittest.main()
