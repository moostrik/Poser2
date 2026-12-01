"""What `build_pipeline`'s parts set on their nodes. Runs on a depthai 3 install, without a device."""

import unittest
from unittest.mock import MagicMock

from modules.camera.oak4.pipeline import add_tracker


class TrackerTest(unittest.TestCase):
    def test_a_lost_track_is_kept_two_seconds_at_the_camera_s_rate(self) -> None:
        for fps, frames in ((50.0, 100), (25.0, 50), (29.97, 60)):
            pipeline = MagicMock()
            add_tracker(pipeline, MagicMock(), MagicMock(), fps)
            pipeline.create.return_value.setTrackletMaxLifespan.assert_called_once_with(frames)


if __name__ == '__main__':
    unittest.main()
