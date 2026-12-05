"""The player masks' labels, as their Script makes them, and their mask of slots on the host. Runs on a depthai 3
install, without a device."""

import unittest

import numpy as np

from modules.camera import NO_SLOT
from modules.camera.oak4.stages.player_masks import player_labels, slot_mask


class PlayerLabelsTest(unittest.TestCase):
    def test_a_track_s_kept_detection_and_those_kept_as_it_get_its_slot(self) -> None:
        groups = [0, 0, 2]
        boxes = [(0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 0.9), (2.0, 2.0, 3.0, 3.0)]
        self.assertEqual(player_labels(groups, boxes, [(7, (0.0, 0.0, 1.0, 1.0))], {7: 3}), [3, 3, NO_SLOT])

    def test_a_track_not_picked_or_not_found_labels_none(self) -> None:
        boxes = [(0.0, 0.0, 1.0, 1.0)]
        self.assertEqual(player_labels([0], boxes, [(7, (0.0, 0.0, 1.0, 1.0))], {}), [NO_SLOT])
        self.assertEqual(player_labels([0], boxes, [(7, (0.5, 0.5, 1.5, 1.5))], {7: 0}), [NO_SLOT])


class SlotMaskTest(unittest.TestCase):
    def test_each_pixel_takes_its_detection_s_slot(self) -> None:
        indices = np.array([[0, 1], [255, 2]], np.uint8)
        image, slots = slot_mask(indices, [4, NO_SLOT, 4])
        assert image is not None
        np.testing.assert_array_equal(image, [[4, NO_SLOT], [NO_SLOT, 4]])
        self.assertEqual(slots, frozenset({4}))

    def test_no_mask_is_none_with_its_slots(self) -> None:
        self.assertEqual(slot_mask(None, [1]), (None, frozenset({1})))


if __name__ == '__main__':
    unittest.main()
