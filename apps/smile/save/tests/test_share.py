"""The share clip's ffmpeg arguments on each chip: the clip with its overlay, the sound from the pipe, and the share's
lighter quality."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from modules import video
from apps.smile.save.share import make_share

HEAD: list[str] = ['-y', '-i', 'clip.mp4', '-i', 'w.png', '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', 'pipe:0',
                   '-filter_complex', '[0:v][1:v]overlay=W-w-24:H-h-24', '-map', '2:a:0']
TAIL: list[str] = ['-c:a', 'aac', '-b:a', '128k', '-shortest', '-movflags', '+faststart', '-metadata', 'comment=c1', 'out.mp4']
ENCODES: dict[video.Hardware, list[str]] = {
    video.Hardware.iGPU: ['-c:v', 'h264_qsv', '-global_quality', '27', '-pix_fmt', 'nv12'],
    video.Hardware.GPU:  ['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '27', '-b:v', '0', '-pix_fmt', 'yuv420p'],
    video.Hardware.CPU:  ['-c:v', 'libx264', '-crf', '25', '-preset', 'veryfast', '-threads', '4', '-pix_fmt', 'yuv420p'],
}


class MakeShareTest(unittest.TestCase):
    def test_the_arguments_on_each_chip(self) -> None:
        for hardware, encode in ENCODES.items():
            with self.subTest(hardware=hardware.name), patch.object(video, 'run') as run, \
                    patch.object(video, 'probe', return_value=MagicMock(comment='c1')):
                make_share('clip.mp4', [('w.png', 'W-w-24:H-h-24')], np.zeros((4, 2), np.float32), 48000, hardware, 'out.mp4')
                self.assertEqual(run.call_args.args[0], HEAD + encode + TAIL)


if __name__ == '__main__':
    unittest.main()
