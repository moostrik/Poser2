"""What the camera's stages set on their nodes. Runs on a depthai 3 install, without a device."""

import unittest
from unittest.mock import MagicMock

from modules.camera.oak4.clip_input import FRAME_STREAM, WARP_STREAM
from modules.camera.oak4.pipeline import CLIPS_INPUT, CLIPS_OUTPUT, WARP_FRAMES_OUTPUT, WARP_OUTPUT, WARPED_CLIPS_SCRIPT, \
    add_warped_clips
from modules.camera.oak4.stages.tracker import add_tracker


class WarpedClipsTest(unittest.TestCase):
    def test_the_frame_goes_out_first_and_then_its_config_and_itself_to_the_warp(self) -> None:
        sent: list[tuple[str, str]] = []
        node = MagicMock()
        node.inputs = {CLIPS_INPUT: MagicMock(**{'get.side_effect': [{FRAME_STREAM: 'frame', WARP_STREAM: 'config'}, StopIteration]})}
        node.outputs = {name: MagicMock(**{'send.side_effect': lambda message, name=name: sent.append((name, message))})
                        for name in (CLIPS_OUTPUT, WARP_OUTPUT, WARP_FRAMES_OUTPUT)}
        with self.assertRaises(StopIteration):
            exec(WARPED_CLIPS_SCRIPT, {'node': node})
        self.assertEqual(sent, [(CLIPS_OUTPUT, 'frame'), (WARP_OUTPUT, 'config'), (WARP_FRAMES_OUTPUT, 'frame')])

    def test_the_frames_are_the_clips_and_the_warp_takes_every_one_with_its_config(self) -> None:
        pipeline, warp = MagicMock(), MagicMock()
        script = pipeline.create.return_value
        script.outputs = {name: MagicMock() for name in (CLIPS_OUTPUT, WARP_OUTPUT, WARP_FRAMES_OUTPUT)}
        frames, _ = add_warped_clips(pipeline, warp)
        self.assertIs(frames, script.outputs[CLIPS_OUTPUT])
        script.outputs[WARP_FRAMES_OUTPUT].link.assert_called_once_with(warp.frames)
        for each in (warp.frames, warp.bgr, warp.configs):
            each.setBlocking.assert_called_once_with(True)


class TrackerTest(unittest.TestCase):
    def test_a_lost_track_is_kept_two_seconds_at_the_camera_s_rate(self) -> None:
        for fps, frames in ((50.0, 100), (25.0, 50), (29.97, 60)):
            pipeline = MagicMock()
            add_tracker(pipeline, MagicMock(), MagicMock(), fps)
            pipeline.create.return_value.setTrackletMaxLifespan.assert_called_once_with(frames)


if __name__ == '__main__':
    unittest.main()
