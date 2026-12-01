"""Does `gl.Image` with a `src` draw as it must: the identity `src` as the plain upload, and a camera frame's
`straight_corners` as the plain upload of its `straight_image`?

An odd-sized BGR image (rows of 21 bytes, not a multiple of 4) through every rotation and mirror; each texture is read
back and compared exactly.

    python scripts/gl_image_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from OpenGL.GL import glFinish  # noqa: E402

import monitor_harness as mh  # noqa: E402
from modules.camera import CameraFrame, FrameType, rotation_reprojection, straight_corners, straight_image  # noqa: E402
from modules.gl import ChannelOrder, Image  # noqa: E402


def uploaded(image: np.ndarray, frame: CameraFrame | None = None) -> np.ndarray:
    """The image's texture as read back: plain, or with the frame's `straight_corners` as its `src`."""
    texture = Image(ChannelOrder.BGR)
    texture.set_from_image(image, straight_corners(frame) if frame is not None else None)
    glFinish()
    pixels = texture.read_to_numpy()
    texture.deallocate()
    assert pixels is not None
    return pixels


window = mh.context()
image = np.random.default_rng(0).integers(0, 255, (5, 7, 3), np.uint8)
failed = 0
for rotation in (0, 90, 180, 270):
    for mirror in (False, True):
        frame = CameraFrame(0, FrameType.VIDEO, image, 0.0, reprojection=rotation_reprojection((7, 5), rotation),
                            mirror=mirror, straightened=False)
        expected = uploaded(np.ascontiguousarray(straight_image(frame)))
        drawn = uploaded(image, frame)
        same = drawn.shape == expected.shape and np.array_equal(drawn, expected)
        failed += not same
        print(f'rotation {rotation:3} mirror {mirror!s:5}: {drawn.shape} '
              f'{"same" if same else "DIFFERENT"} (largest {int(np.abs(drawn.astype(int) - expected.astype(int)).max()) if drawn.shape == expected.shape else "-"})')
print('all the same' if not failed else f'{failed} different')
sys.exit(1 if failed else 0)
