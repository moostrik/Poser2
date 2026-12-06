"""`read_attachment`: an attachment found by its name among others, a large one, none in a file without or under
another name, a file cut short."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules import video
from modules.video.process import run

NDJSON: str = 'mimetype=application/x-ndjson'


@unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
class ReadAttachmentTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder: Path = Path(folder.name)

    def attached(self, name: str, data: bytes) -> Path:
        path: Path = self.folder / name
        path.write_bytes(data)
        return path

    def clip(self, *attached: Path) -> Path:
        """An `.mkv` of a few frames with `attached` attached, each by its file name."""
        video_file: Path = self.folder / 'clip.mkv'
        writer = video.ClipWriter(str(video_file), 30.0, video.h264_encode(video.Hardware.CPU))
        for _ in range(5):
            writer.add(np.zeros((48, 64, 3), np.uint8))
        writer.close()
        args: list[str] = []
        for i, path in enumerate(attached):
            args += ['-attach', str(path), f'-metadata:s:t:{i}', NDJSON, f'-metadata:s:t:{i}', f'filename={path.name}']
        out: Path = self.folder / 'out.mkv'
        run(['-y', '-i', str(video_file), '-c', 'copy', *args, str(out)])
        return out

    def test_an_attachment_is_found_by_its_name_among_others(self) -> None:
        first = self.attached('captures.jsonl', b'{"version": 3}\n{"frame": 0}\n')
        second = self.attached('readings.jsonl', b'{"name": "readings"}\n')
        path: Path = self.clip(first, second)
        self.assertEqual(video.read_attachment(path, 'captures.jsonl'), first.read_bytes())
        self.assertEqual(video.read_attachment(path, 'readings.jsonl'), second.read_bytes())
        self.assertIsNone(video.read_attachment(path, 'poses.jsonl'))

    def test_a_large_attachment(self) -> None:
        attached = self.attached('lines.jsonl', np.random.default_rng(0).integers(0, 256, 3_000_000, np.uint8).tobytes())
        self.assertEqual(video.read_attachment(self.clip(attached), 'lines.jsonl'), attached.read_bytes())

    def test_a_file_without_an_attachment_has_none(self) -> None:
        self.assertIsNone(video.read_attachment(self.clip(), 'lines.jsonl'))

    def test_a_file_cut_short_has_none_wherever_it_is_cut(self) -> None:
        data: bytes = b''.join(b'{"frame": %d}\n' % i for i in range(200))
        path: Path = self.clip(self.attached('lines.jsonl', data))
        whole: bytes = path.read_bytes()
        start: int = whole.index(data)
        cut: Path = self.folder / 'cut.mkv'
        for length in [*range(0, start, 7), start, start + 1, start + len(data) - 1]:
            cut.write_bytes(whole[:length])
            self.assertIsNone(video.read_attachment(cut, 'lines.jsonl'), length)
        cut.write_bytes(whole[:start + len(data)])
        self.assertEqual(video.read_attachment(cut, 'lines.jsonl'), data)

    def test_what_is_no_matroska_has_none(self) -> None:
        path: Path = self.folder / 'other.mkv'
        for content in (b'', b'\x00' * 100, b'not a clip', b'\xff' * 1000):
            path.write_bytes(content)
            self.assertIsNone(video.read_attachment(path, 'lines.jsonl'), content[:10])

    def test_a_file_that_cannot_be_read_raises(self) -> None:
        with self.assertRaises(OSError):
            video.read_attachment(self.folder / 'missing.mkv', 'lines.jsonl')


if __name__ == '__main__':
    unittest.main()
