"""The camera's crop of a player: its rectangle against the PC's on the same boxes, and the Script's source holding the
function tested. Runs without a device, on a depthai 3 install (`.venv`)."""

import unittest

import depthai as dai
import numpy as np

from modules.camera.oak4.models import POSE_CROP_PADDING
from modules.camera.oak4.pose_crop import crop_rectangle, crop_script
from modules.camera.oak4.pose_gather import GATHER_SCRIPT
from modules.utils import Rect

FRAME: tuple[int, int] = (992, 800)
CROP: tuple[int, int] = (192, 256)
BOXES: list[Rect] = [Rect(0.35, 0.15, 0.2, 0.8),        # standing: the height counts
                     Rect(0.1, 0.5, 0.7, 0.2),          # arms out: the width counts
                     Rect(0.77, 0.14, 0.23, 0.86),      # at the frame's edge, its crop past it
                     Rect(0.0, 0.0, 1.0, 1.0),
                     Rect(0.5, 0.5, 0.01, 0.015)]


def rectangle(box: Rect) -> tuple[float, float, float, float]:
    return crop_rectangle(box.x, box.y, box.x + box.width, box.y + box.height, *FRAME, *CROP, POSE_CROP_PADDING)


class CropRectangleTest(unittest.TestCase):
    def test_it_is_the_pc_s(self) -> None:
        for box in BOXES:
            with self.subTest(box=box):
                padded = box.zoom(1.0 + POSE_CROP_PADDING).denormalized(Rect(0.0, 0.0, *map(float, FRAME)))
                on_pc = Rect(0, 0, *CROP).aspect_fill(padded)       # as `CropExtractor` cuts it
                x, y, width, height = rectangle(box)
                np.testing.assert_allclose((x - width / 2.0, y - height / 2.0, width, height),
                                           (on_pc.x, on_pc.y, on_pc.width, on_pc.height), atol=1e-6)

    def test_it_has_the_model_s_aspect_and_the_pc_s_padding(self) -> None:
        for box in BOXES:
            _, _, width, height = rectangle(box)
            self.assertAlmostEqual(width / height, CROP[0] / CROP[1])
        self.assertAlmostEqual(rectangle(BOXES[0])[3], 0.8 * FRAME[1] * 1.25)

    def test_the_script_runs_the_function_tested(self) -> None:
        source: str = crop_script(*CROP, dai.ImgFrame.Type.BGR888i)
        compile(source, 'script', 'exec')
        compile(GATHER_SCRIPT, 'script', 'exec')
        scope: dict = {}
        exec(source[:source.index('try:')], scope)          # what the device defines before its loop
        for box in BOXES:
            self.assertEqual(scope['crop_rectangle'](box.x, box.y, box.x + box.width, box.y + box.height, *FRAME, *CROP,
                                                     POSE_CROP_PADDING), rectangle(box))


if __name__ == '__main__':
    unittest.main()
