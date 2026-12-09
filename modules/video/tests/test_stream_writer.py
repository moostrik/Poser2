"""`StreamWriter`: gray and 12-bit gray pictures through their encoders and back: lossy on the iGPU, 12-bit on the CPU,
exact bit for bit on the GPU and the CPU, and refused exact on the iGPU, which has no lossless mode; each stream tagged
full range, its codes' ends back as they went in; a picture the chip's trial refuses is encoded on the CPU."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules import video
from modules.video import Fidelity, PixelFormat, StreamReader, StreamWriter

WIDTH, HEIGHT, FRAMES = 480, 304, 20


def gray_frames() -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for i in range(FRAMES):
        frame = np.random.default_rng(i).integers(0, 256, (HEIGHT, WIDTH), dtype=np.uint8)
        frame[100:200, 50 + i:150 + i] = 80
        frames.append(frame)
    return frames


def check_12_bit(test: unittest.TestCase, hardware: video.Hardware) -> None:
    """A lossy 12-bit picture on `hardware` comes back close."""
    frames = [np.full((HEIGHT, WIDTH), 1300, np.uint16) for _ in range(FRAMES)]
    for i, frame in enumerate(frames):
        frame[100:200, 50 + i:150 + i] = 500
    read = round_trip(frames, PixelFormat.GRAY12, Fidelity.LOSSY, hardware, quality=10)
    test.assertEqual(len(read), FRAMES)
    for frame, back in zip(frames, read):
        test.assertEqual((back.shape, back.dtype), ((HEIGHT, WIDTH), np.uint16))
        test.assertLess(np.percentile(np.abs(back.astype(int) - frame.astype(int)), 99), 14)


def round_trip(frames: list[np.ndarray], pixel_format: PixelFormat, fidelity: Fidelity, hardware: video.Hardware,
               quality: int = 0, ranges: list[bool] | None = None) -> list[np.ndarray]:
    """The frames written by a `StreamWriter` and read back by a `StreamReader` of the same pixel format; whether the
    stream is tagged full range into `ranges`."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'track.mp4'
        writer = StreamWriter(pixel_format, fidelity, hardware, keyframe_interval=10, quality=quality)
        writer.start(str(path), 50.0)
        time.sleep(0.05)
        for frame in frames:
            writer.submit_frame(frame)
        writer.stop()
        assert not writer.failed
        info: video.StreamInfo = video.probe(str(path))
        assert info.frames == len(frames)
        if ranges is not None:
            ranges.append(info.full_range)
        read: list[np.ndarray] = []
        reader = StreamReader(0, 'track', lambda _c, _t, frame, _chunk, _id: read.append(frame.copy()), False, fps=1000.0,
                              pixel_format=pixel_format)
        reader.load(str(path), 0)
        while not reader.is_loaded():
            time.sleep(0.01)
        reader.play()
        while reader.is_playing():
            time.sleep(0.01)
        reader.join()
    return read


IGPU_GRAY: bool = video.available() and video.picture_encoder_works(PixelFormat.GRAY, Fidelity.LOSSY, video.Hardware.iGPU)
IGPU_GRAY12: bool = video.available() and video.picture_encoder_works(PixelFormat.GRAY12, Fidelity.LOSSY, video.Hardware.iGPU)


@unittest.skipUnless(IGPU_GRAY, 'the iGPU encodes no gray picture')
class IgpuTest(unittest.TestCase):
    def test_a_lossy_gray_picture_comes_back_close(self) -> None:
        frames = [np.full((HEIGHT, WIDTH), 230, np.uint8) for _ in range(FRAMES)]
        for i, frame in enumerate(frames):
            frame[100:200, 50 + i:150 + i] = 80
        read = round_trip(frames, PixelFormat.GRAY, Fidelity.LOSSY, video.Hardware.iGPU)
        self.assertEqual(len(read), FRAMES)
        for frame, back in zip(frames, read):
            self.assertEqual(back.shape, (HEIGHT, WIDTH))
            self.assertLess(float(np.abs(back.astype(np.int32) - frame).mean()), 3.0)

    @unittest.skipUnless(IGPU_GRAY12, 'the iGPU encodes no 12-bit picture')
    def test_a_lossy_12_bit_picture_comes_back_close(self) -> None:
        check_12_bit(self, video.Hardware.iGPU)

    def test_a_lossy_gray_picture_is_full_range(self) -> None:
        frames = [np.zeros((HEIGHT, WIDTH), np.uint8) for _ in range(FRAMES)]
        for frame in frames:
            frame[:, WIDTH // 2:] = 255
        ranges: list[bool] = []
        read = round_trip(frames, PixelFormat.GRAY, Fidelity.LOSSY, video.Hardware.iGPU, ranges=ranges)
        self.assertEqual(ranges, [True])
        for back in read:
            self.assertLessEqual(int(np.median(back[:, :WIDTH // 2 - 16])), 1)
            self.assertGreaterEqual(int(np.median(back[:, WIDTH // 2 + 16:])), 254)

    @unittest.skipUnless(IGPU_GRAY12, 'the iGPU encodes no 12-bit picture')
    def test_a_lossy_12_bit_picture_is_full_range(self) -> None:
        frames = [np.zeros((HEIGHT, WIDTH), np.uint16) for _ in range(FRAMES)]
        for frame in frames:
            frame[:, WIDTH // 2:] = 4095
        ranges: list[bool] = []
        read = round_trip(frames, PixelFormat.GRAY12, Fidelity.LOSSY, video.Hardware.iGPU, quality=10, ranges=ranges)
        self.assertEqual(ranges, [True])
        for back in read:
            self.assertLessEqual(int(np.median(back[:, :WIDTH // 2 - 16])), 16)
            self.assertGreaterEqual(int(np.median(back[:, WIDTH // 2 + 16:])), 4080)

    def test_an_exact_picture_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            StreamWriter(PixelFormat.GRAY, Fidelity.EXACT, video.Hardware.iGPU)


class ExactTest(unittest.TestCase):
    def check(self, hardware: video.Hardware) -> None:
        frames = gray_frames()
        frames[0][0, :2] = (0, 255)
        ranges: list[bool] = []
        read = round_trip(frames, PixelFormat.GRAY, Fidelity.EXACT, hardware, ranges=ranges)
        self.assertEqual(ranges, [True])
        self.assertEqual(len(read), FRAMES)
        for frame, back in zip(frames, read):
            np.testing.assert_array_equal(back, frame)

    @unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.GPU), 'no GPU encoder')
    def test_an_exact_gray_picture_comes_back_bit_for_bit_on_the_gpu(self) -> None:
        self.check(video.Hardware.GPU)

    @unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
    def test_an_exact_gray_picture_comes_back_bit_for_bit_on_the_cpu(self) -> None:
        self.check(video.Hardware.CPU)


@unittest.skipUnless(video.available(), 'ffmpeg not on the PATH')
class CpuTest(unittest.TestCase):
    def test_a_lossy_12_bit_picture_comes_back_close_on_the_cpu(self) -> None:
        check_12_bit(self, video.Hardware.CPU)

    def test_a_picture_the_chip_refuses_is_encoded_on_the_cpu(self) -> None:
        video.picture_hardware.cache_clear()
        try:
            with patch('modules.video.stream.picture_format.encode_works', return_value=False):
                writer = StreamWriter(PixelFormat.GRAY12, Fidelity.LOSSY, video.Hardware.iGPU, quality=10)
            self.assertEqual(writer.hardware, video.Hardware.CPU)
            self.assertIn('libx265', writer.encode)
        finally:
            video.picture_hardware.cache_clear()


if __name__ == '__main__':
    unittest.main()
