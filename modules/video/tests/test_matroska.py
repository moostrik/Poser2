"""`read_attachment`: the attachment of a chunk the recorder made, none in a file without, a file cut short."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules import video
from modules.video.process import run

CHUNK: Path = Path(__file__).parents[2] / 'recording' / 'tests' / 'version_2' / '0_000.mkv'     # kept, made by the recorder


def dumped(path: Path, folder: Path) -> bytes:
    """The attachment as ffmpeg dumps it."""
    dump: Path = folder / 'dump'
    run(['-y', '-dump_attachment:t:0', str(dump), '-i', str(path), '-t', '0', '-f', 'null', '-'])
    return dump.read_bytes()


@unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
class ReadAttachmentTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder: Path = Path(folder.name)

    def clip(self, *output: str) -> Path:
        """An `.mkv` of a few frames, `output` among its arguments."""
        video_file: Path = self.folder / 'clip.mkv'
        writer = video.ClipWriter(str(video_file), 30.0, video.h264_encode(video.Hardware.CPU))
        for _ in range(5):
            writer.add(np.zeros((48, 64, 3), np.uint8))
        writer.close()
        path: Path = self.folder / 'out.mkv'
        run(['-i', str(video_file), '-c', 'copy', *output, str(path)])
        return path

    def test_the_attachment_of_a_chunk_the_recorder_made(self) -> None:
        data: bytes | None = video.read_attachment(CHUNK)
        assert data is not None
        self.assertEqual(data, dumped(CHUNK, self.folder))
        self.assertIn(b'"version": 2', data.splitlines()[0])

    def test_a_large_attachment(self) -> None:
        attached: Path = self.folder / 'lines.jsonl'
        attached.write_bytes(np.random.default_rng(0).integers(0, 256, 3_000_000, np.uint8).tobytes())
        path: Path = self.clip('-attach', str(attached), '-metadata:s:t:0', 'mimetype=application/x-ndjson')
        self.assertEqual(video.read_attachment(path), attached.read_bytes())

    def test_a_file_without_an_attachment_has_none(self) -> None:
        self.assertIsNone(video.read_attachment(self.clip()))

    def test_a_file_cut_short_has_none_wherever_it_is_cut(self) -> None:
        whole: bytes = CHUNK.read_bytes()
        data: bytes | None = video.read_attachment(CHUNK)
        assert data is not None
        start: int = whole.index(data)
        cut: Path = self.folder / 'cut.mkv'
        for length in [*range(0, start, 7), start, start + 1, start + len(data) - 1]:
            cut.write_bytes(whole[:length])
            self.assertIsNone(video.read_attachment(cut), length)
        cut.write_bytes(whole[:start + len(data)])
        self.assertEqual(video.read_attachment(cut), data)

    def test_what_is_no_matroska_has_none(self) -> None:
        path: Path = self.folder / 'other.mkv'
        for content in (b'', b'\x00' * 100, b'not a clip', b'\xff' * 1000):
            path.write_bytes(content)
            self.assertIsNone(video.read_attachment(path), content[:10])

    def test_a_file_that_cannot_be_read_raises(self) -> None:
        with self.assertRaises(OSError):
            video.read_attachment(self.folder / 'missing.mkv')


if __name__ == '__main__':
    unittest.main()
