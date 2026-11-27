"""What the host does for a frame the camera leaves alone: NV12 unpadded. Runs on a depthai 3 install."""

import unittest
from types import SimpleNamespace

import numpy as np

from modules.camera.oak4.messages import packed_nv12


class PackedNv12Test(unittest.TestCase):
    def test_the_padding_comes_off_both_planes(self) -> None:
        width, height, stride, plane_height = 4, 2, 6, 4
        data = np.full(stride * plane_height * 3 // 2, 255, dtype=np.uint8)     # padding is 255 everywhere
        data[:4] = [1, 2, 3, 4]
        data[stride:stride + 4] = [5, 6, 7, 8]
        uv_start: int = stride * plane_height
        data[uv_start:uv_start + 4] = [9, 10, 11, 12]
        frame = SimpleNamespace(getWidth=lambda: width, getHeight=lambda: height, getStride=lambda: stride,
                                getPlaneHeight=lambda: plane_height, getData=lambda: data)
        np.testing.assert_array_equal(packed_nv12(frame), [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])


if __name__ == '__main__':
    unittest.main()
