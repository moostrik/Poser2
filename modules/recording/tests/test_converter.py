"""The converter's machinery (`modules/recording/converter.py`) on small H.264 clips with B-frames made with ffmpeg: a
copy keeps every packet and its timestamps, a join is stamped at a rate with each frame as far from its decode as in
its source, the check refuses a copy whose packets differ, and a folder is written whole or not at all."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from modules.recording import ConvertError, check_picture, copy_picture, read_stream, write_folder
from modules.video import available, run


def make_clip(path: Path, frames: int, rate: int = 30, first: int = 0) -> None:
    """A clip of `frames` frames at `rate`, with B-frames, its pictures from `first` on."""
    run(['-y', '-f', 'lavfi', '-i', f'testsrc=size=64x48:rate={rate}', '-vf', f'trim=start_frame={first}',
         '-frames:v', str(frames), '-c:v', 'libx264', '-bf', '2', '-pix_fmt', 'yuv420p', str(path)], timeout=60)


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class CopyPictureTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root: Path = Path(folder.name)
        self.first: Path = self.root / 'first.mp4'
        self.second: Path = self.root / 'second.mp4'
        make_clip(self.first, 12)
        make_clip(self.second, 7, first=12)

    def test_a_copy_keeps_every_packet_and_its_timestamps(self) -> None:
        target = self.root / 'copy.mp4'
        copy_picture([self.first], target)
        source, copied = read_stream(self.first), read_stream(target)
        self.assertEqual(copied, source)
        self.assertNotEqual([p.pts for p in source.packets], [p.dts for p in source.packets])     # it has B-frames

    def test_a_join_is_stamped_at_a_rate_in_its_decode_order(self) -> None:
        target = self.root / 'joined.mp4'
        copy_picture([self.first, self.second], target, 23.0)
        source = read_stream(self.first).packets + read_stream(self.second).packets
        copied = read_stream(target).packets
        self.assertEqual([p.data for p in copied], [p.data for p in source])
        frame = Fraction(1, 23)
        self.assertEqual(sorted(p.pts for p in copied), [i * frame for i in range(19)])
        self.assertEqual([(p.pts - p.dts) / frame for p in copied], [(p.pts - p.dts) / p.duration for p in source])

    def test_several_sources_need_a_rate(self) -> None:
        with self.assertRaises(ConvertError):
            copy_picture([self.first, self.second], self.root / 'joined.mp4')

    def test_the_check_refuses_other_packets(self) -> None:
        with self.assertRaises(ConvertError):
            check_picture([self.first], self.second)


class WriteFolderTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output: Path = Path(folder.name) / 'take'

    def test_a_whole_folder_is_renamed_into_place(self) -> None:
        self.assertEqual(write_folder(self.output, lambda part: (part / 'a.csv').write_text('x')), self.output)
        self.assertEqual([p.name for p in self.output.iterdir()], ['a.csv'])
        with self.assertRaises(FileExistsError):
            write_folder(self.output, lambda part: None)

    def test_a_failed_write_leaves_nothing(self) -> None:
        def fail(part: Path) -> None:
            (part / 'a.csv').write_text('x')
            raise ConvertError('no')
        with self.assertRaises(ConvertError):
            write_folder(self.output, fail)
        self.assertEqual(list(self.output.parent.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
