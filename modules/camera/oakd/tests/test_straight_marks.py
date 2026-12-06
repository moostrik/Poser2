"""An OAK-D marks its frames and its tracklets alike: straight from its warp or a straight recording, else not. Runs without
a device, on a depthai 2 install (`.venv-oakd`)."""

import unittest
from unittest.mock import MagicMock

import numpy as np

from modules.camera import CameraSettings, ClipInfo, FrameType, ImuSettings, Projection
from modules.camera.oakd.settings import ReprojectionPlacement
from modules.camera.oakd import Camera, OakDeviceSettings, OakReprojectionSettings, OakSensorSettings


def marks(placement: ReprojectionPlacement, recording: ClipInfo | None = None) -> list[bool]:
    camera = Camera(CameraSettings(),
                    clips=MagicMock() if recording is not None else None, projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=OakReprojectionSettings(reprojection_placement=placement))
    if recording is not None:
        camera._info_callback(recording)
    found: list = []
    camera.add_frame_callback(found.append)
    camera.add_tracklet_callback(found.append)
    camera.running = True
    camera._emit_frame(FrameType.VIDEO, np.zeros((4, 6), np.uint8), 1.0, 1.0)
    camera._emit_tracklets([], 1.0, 1.0)
    return [each.straightened for each in found]


class StraightMarksTest(unittest.TestCase):
    def test_live_it_is_the_warp_s(self) -> None:
        self.assertEqual(marks(ReprojectionPlacement.CAMERA), [True, True])
        self.assertEqual(marks(ReprojectionPlacement.PC), [False, False])

    def test_fed_at_the_pc_it_is_the_recording_s(self) -> None:
        for straight, marked in ((True, True), (None, True), (False, False)):
            self.assertEqual(marks(ReprojectionPlacement.PC, ClipInfo(0, straight, None, None, None, False)), [marked, marked])


if __name__ == '__main__':
    unittest.main()
