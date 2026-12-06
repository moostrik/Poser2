"""An OAK-D marks its frames and its tracklets alike: straight from its warp or a straight recording, else not. Runs without
a device, on a depthai 2 install (`.venv-oakd`)."""

import unittest
from unittest.mock import MagicMock

import numpy as np

from modules.camera import COLOR_TRACK, READINGS_TRACK, CameraSettings, CameraTrackCodec, FrameReadings, FrameType, ImuSettings, Projection
from modules.recording import Capture, LineSample, SourceFrame
from modules.camera.oakd.settings import ReprojectionPlacement
from modules.camera.oakd import Camera, OakDeviceSettings, OakReprojectionSettings, OakSensorSettings


def recording(cam_id: int, straightened: bool | None, readings: FrameReadings | None = None) -> Capture:
    """A recording's first capture of a camera, as the player hands it to the info callback: its color's info and
    its readings."""
    held = {h.name: h.with_info({'straightened': straightened, 'mirror': False} if h.name == COLOR_TRACK else {})
            for h in CameraTrackCodec(depth=False).headers}
    value = {'tilt': readings.tilt, 'roll': readings.roll, 'exposure': readings.exposure, 'iso': readings.iso} if readings is not None else None
    return Capture(cam_id, 1.0, SourceFrame(0, 0), {}, {}, {READINGS_TRACK: LineSample(1.0, None, {'readings': value, 'source_frame': None})}, held)


def marks(placement: ReprojectionPlacement, recording_capture: Capture | None = None) -> list[bool]:
    camera = Camera(CameraSettings(),
                    clips=MagicMock() if recording_capture is not None else None, projection=Projection.CYLINDRICAL, fov=127.0, device=OakDeviceSettings(), imu=ImuSettings(), sensor=OakSensorSettings(), reprojection=OakReprojectionSettings(reprojection_placement=placement))
    if recording_capture is not None:
        camera._info_callback(recording_capture)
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
            self.assertEqual(marks(ReprojectionPlacement.PC, recording(0, straight)), [marked, marked])


if __name__ == '__main__':
    unittest.main()
