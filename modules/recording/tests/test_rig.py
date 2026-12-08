"""Several cameras recorded with the producers' codecs and played back through the real encoders: two with unlike
following tracks, and a rig of three unsynced cameras with the same data, color only and with depth."""

import tempfile
import time
import unittest
from pathlib import Path
from typing import Callable

import numpy as np

from modules import video
from modules.camera import COLOR_TRACK, DEPTH_TRACK, TRACKLETS_TRACK, FrameType
from modules.perception import POSES_TRACK
from modules.recording import Capture, ChunkFiles, Recorder, ChunkSettings, TrackCodec, read_captures, read_line_samples
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.player.chunk_readers import ChunkReaders, Decoding
from modules.recording.tests.recordings import CAMERA, DEPTH_CAMERA, POSES, TRACKLETS, depth_frame, files, \
    stream_frames, cam_frame, cam_tracklets, headers, pose_item, record, player, Played, collect, FPS, SPLIT, COUNT


def split(rec: Recorder) -> None:
    """The split button of a recorder that cuts its recording into chunks."""
    assert rec.chunk_settings is not None
    ChunkSettings.split.fire(rec.chunk_settings)


def two_cameras(rec: Recorder) -> None:
    """Camera 0 with color, tracklets and poses; camera 1 color only, 3 ms after camera 0, its every fifth frame lost
    live. A split after frame `SPLIT - 1`."""
    for i in range(COUNT):
        if i == SPLIT:
            time.sleep(0.3)
            split(rec)
            time.sleep(0.3)
        t: float = 100.0 + i / FPS
        rec.submit(CAMERA, cam_frame(0, i * 4 % 250, t))
        rec.submit(TRACKLETS, cam_tracklets(0, t))
        rec.submit(POSES, pose_item(t))
        if i % 5 != 4:
            rec.submit(CAMERA, cam_frame(1, i * 4 % 250, t + 0.003))
        time.sleep(0.003)


def times(chunk: ChunkFiles) -> list[float]:
    """A chunk's recorded capture times."""
    return [line.timestamp for line in read_captures(chunk).lines]


def line_times(chunk: ChunkFiles, track: str) -> list[float]:
    """The recorded capture times of a chunk's samples of a line track; none for a track it does not hold."""
    return [sample.timestamp for sample in read_line_samples(chunk, track) or []]


def color_names(recording: Path, cam: str = '*') -> list[str]:
    """The names of a recording's color files, a camera's for `cam`."""
    return sorted(p.name for p in recording.glob(f'{cam}_{COLOR_TRACK}_*.mp4'))


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class SeveralCamerasTest(unittest.TestCase):
    """Two cameras with unlike following tracks recorded and played back through the real encoders."""
    CODECS: list[TrackCodec] = [CAMERA, TRACKLETS, POSES]

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.folder.name)
        cls.recording = record(cls.root, cls.CODECS, 2, two_cameras, chunks=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def test_the_chunks_are_cut_at_one_capture_time(self) -> None:
        self.assertEqual(color_names(self.recording), [files(self.recording, k, c).picture(COLOR_TRACK).name for c in (0, 1) for k in (0, 1)])
        lost = lambda lo, hi: sum(1 for i in range(lo, hi) if i % 5 == 4)
        for cam, chunk, count, follows in ((0, 0, SPLIT, True), (0, 1, COUNT - SPLIT, True),
                                           (1, 0, SPLIT - lost(0, SPLIT), False), (1, 1, COUNT - SPLIT - lost(SPLIT, COUNT), False)):
            path = files(self.recording, chunk, cam)
            self.assertEqual(len(times(path)), count, (cam, chunk))
            self.assertEqual(stream_frames(path.picture(COLOR_TRACK)), count)
            self.assertEqual(bool(line_times(path, TRACKLETS_TRACK)), follows)
            self.assertEqual(bool(line_times(path, POSES_TRACK)), follows)
        cut: float = 100.0 + (SPLIT - 0.5) / FPS
        for cam in (0, 1):
            self.assertLess(times(files(self.recording, 0, cam))[-1], cut)
            self.assertGreater(times(files(self.recording, 1, cam))[0], cut)

    def test_both_play_on_the_recorded_time_with_their_own_tracks(self) -> None:
        play = player(self.root, 2, headers(self.CODECS))
        play.settings.folder = self.recording.name
        played: list[Played] = []
        collect(play, played, CAMERA)
        play.start()
        try:
            deadline = time.perf_counter() + 10.0
            expected: int = 2 * COUNT - (COUNT // 5)
            while len(played) < expected + 10 and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            play.settings.stop = True
            play.stop()

        def first_loop(cam: int) -> list[Played]:
            """A camera's frames up to where the loop starts again: its recorded time going back."""
            own = [p for p in played if p[0] == cam and p[1] == FrameType.VIDEO and p[3] is not None]
            return own[:next((i for i in range(1, len(own)) if (own[i][3] or 0.0) < (own[i - 1][3] or 0.0)), len(own))]

        colors = {cam: first_loop(cam) for cam in (0, 1)}
        self.assertEqual(len(colors[0]), COUNT)
        self.assertEqual(len(colors[1]), COUNT - COUNT // 5)
        for p in colors[0]:
            self.assertIn(TRACKLETS_TRACK, p[5].lines)
            self.assertEqual(p[5].lines[TRACKLETS_TRACK].timestamp, p[3])      # each following line at its capture
        for p in colors[1]:
            self.assertNotIn(TRACKLETS_TRACK, p[5].lines)
            self.assertNotIn(POSES_TRACK, p[5].lines)
        # One origin for both cameras across the split: each capture on the play's clock is its recorded one moved
        # by the same amount, a catch-up would move it; the first frames are left out, where the decoders start
        offsets = np.array([p[4] - p[3] for cam in (0, 1) for p in colors[cam] if p[3] is not None and p[3] > 100.0 + 5.0 / FPS])
        self.assertLess(float(offsets.max() - offsets.min()), 0.002)
        for cam in (0, 1):
            recorded = [p[3] for p in colors[cam]]
            self.assertEqual(recorded, sorted(recorded))

    def test_a_seek_lands_both_cameras_at_one_recorded_time(self) -> None:
        folder = RecordingFolder.find(self.root / 'recordings')[self.recording.name]
        decoding = Decoding(False, False, video.Hardware.iGPU, FPS)
        for lo in (3, 4, 9):
            readers = ChunkReaders(folder, 1, lo, None, 2, headers(self.CODECS), lambda *_: None, decoding)
            try:
                reference = readers.cameras[0].captures.lines[lo].timestamp
                first, _ = readers._range(1, lo, None)
                landed = readers.cameras[1].captures.lines[first].timestamp
                self.assertGreaterEqual(landed, reference - 0.5 / FPS)     # its frame of the same round, or the next one where that was lost
                self.assertLess(landed - reference, 1.5 / FPS)
                self.assertEqual(readers.tracks, {0: {COLOR_TRACK}, 1: {COLOR_TRACK}})
            finally:
                readers.stop()
                readers.join()


RIG: int = 3                        # cameras of one rig, as hd_trio's
OFFSETS: list[float] = [0.0, 0.007, 0.013]  # each camera's capture after camera 0's: the cameras run unsynced
LOST: list[int] = [7, 11, 13]       # each camera loses every so many frames live, unlike the others


def rig(camera: TrackCodec, with_depth: bool) -> Callable[[Recorder], None]:
    """Every camera of a rig with the same data: color, tracklets and poses, and depth for all or none. A split after
    frame `SPLIT - 1`."""
    def feed(rec: Recorder) -> None:
        for i in range(COUNT):
            if i == SPLIT:
                time.sleep(0.3)
                split(rec)
                time.sleep(0.3)
            for cam in range(RIG):
                if i % LOST[cam] == LOST[cam] - 1:
                    continue
                t: float = 100.0 + i / FPS + OFFSETS[cam]
                rec.submit(camera, cam_frame(cam, (i * 4 + cam * 60) % 250, t))
                if with_depth:
                    rec.submit(camera, depth_frame(1000 + i * 30, t, cam_id=cam, size=(160, 120)))
                rec.submit(TRACKLETS, cam_tracklets(cam, t))
                rec.submit(POSES, pose_item(t, cam))
            time.sleep(0.004)
    return feed


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class RigTest(unittest.TestCase):
    """The cameras of one rig, as hd_trio's and white_space's: one folder, every camera with the same data, recorded
    and played back together in step."""

    def check(self, with_depth: bool) -> None:
        kept = lambda cam, lo, hi: sum(1 for i in range(lo, hi) if i % LOST[cam] != LOST[cam] - 1)
        camera = DEPTH_CAMERA if with_depth else CAMERA
        codecs: list[TrackCodec] = [camera, TRACKLETS, POSES]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            recording = record(root, codecs, RIG, rig(camera, with_depth), chunks=True)

            self.assertEqual(color_names(recording), sorted(files(recording, k, c).picture(COLOR_TRACK).name
                                                            for c in range(RIG) for k in (0, 1)))
            cut: float = 100.0 + (SPLIT - 0.5) / FPS
            for cam in range(RIG):
                for chunk, (lo, hi) in enumerate(((0, SPLIT), (SPLIT, COUNT))):
                    path = files(recording, chunk, cam)
                    captured = times(path)
                    self.assertEqual(len(captured), kept(cam, lo, hi), (cam, chunk))
                    self.assertEqual(stream_frames(path.picture(COLOR_TRACK)), len(captured))
                    if with_depth:
                        self.assertEqual(stream_frames(path.picture(DEPTH_TRACK)), len(captured))
                    self.assertEqual(line_times(path, TRACKLETS_TRACK), captured)
                    self.assertEqual(line_times(path, POSES_TRACK), captured)
                    # one cut for the rig: every camera's chunk 0 ends and chunk 1 starts at the same moment
                    if chunk == 0:
                        self.assertLess(captured[-1], cut + OFFSETS[cam])
                    else:
                        self.assertGreater(captured[0], cut)

            play = player(root, RIG, headers(codecs))
            play.settings.folder = recording.name
            played: list[Played] = []
            drifts: list[float] = []
            collect(play, played, camera)
            play.add_capture_callback(lambda _capture: drifts.append(play.get_drift()))
            play.start()
            try:
                deadline = time.perf_counter() + 10.0
                per_loop: int = sum(kept(c, 0, COUNT) for c in range(RIG)) * (2 if with_depth else 1)
                while len(played) < per_loop + 10 and time.perf_counter() < deadline:
                    time.sleep(0.01)
            finally:
                play.settings.stop = True
                play.stop()

        def first_loop(cam: int, kind: FrameType) -> list[Played]:
            own = [p for p in played if p[0] == cam and p[1] == kind and p[3] is not None]
            return own[:next((i for i in range(1, len(own)) if (own[i][3] or 0.0) < (own[i - 1][3] or 0.0)), len(own))]

        offsets: list[float] = []
        for cam in range(RIG):
            colors = first_loop(cam, FrameType.VIDEO)
            self.assertEqual(len(colors), kept(cam, 0, COUNT), cam)
            self.assertEqual(len(first_loop(cam, FrameType.DEPTH)), len(colors) if with_depth else 0)
            recorded = [(i * 4 + cam * 60) % 250 for i in range(COUNT) if i % LOST[cam] != LOST[cam] - 1]
            self.assertLessEqual(max(abs(p[2] - v) for p, v in zip(colors, recorded)), 2)    # its own frames, in order
            for p in colors:
                capture: Capture = p[5]
                self.assertIn(TRACKLETS_TRACK, capture.lines)
                self.assertIn(POSES_TRACK, capture.lines)
            offsets += [p[4] - p[3] for p in colors if p[3] is not None and p[3] > 100.0 + 5.0 / FPS]
        # one clock for the rig across the split: every camera's frames at their recorded times on one origin
        self.assertLess(max(offsets) - min(offsets), 0.002)
        # the cameras play side by side: never more than a frame and a camera's offset apart
        self.assertLess(float(np.median(drifts)), 1000.0 / FPS + 13.0 + 2.0)

    def test_a_rig_without_depth(self) -> None:
        self.check(False)

    def test_a_rig_with_depth(self) -> None:
        self.check(True)


def split_then_stop(after: list[int], more: int) -> Callable[[Recorder], None]:
    """Two cameras of `SPLIT` captures each, a split, then one capture after the split time on each camera in
    `after`, then `more` captures on both, then the stop."""
    def feed(rec: Recorder) -> None:
        for i in range(SPLIT):
            for cam in (0, 1):
                rec.submit(CAMERA, cam_frame(cam, i * 4, 100.0 + i / FPS))
            time.sleep(0.003)
        split(rec)
        deadline: float = time.perf_counter() + 5.0
        while rec.split_requested.is_set() and time.perf_counter() < deadline:
            time.sleep(0.01)
        for i in range(SPLIT, SPLIT + 1 + more):
            for cam in (after if i == SPLIT else (0, 1)):
                rec.submit(CAMERA, cam_frame(cam, i * 4, 100.0 + i / FPS))
            time.sleep(0.003)
    return feed


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class SplitStopTest(unittest.TestCase):
    """A stop while a split waits: every camera ends at the same chunk, with every capture handed in."""

    def chunks(self, feed: Callable[[Recorder], None]) -> dict[int, list[list[float]]]:
        """Each camera's chunks, as the recorded times of their captures; each chunk's stream holds as many."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            recording = record(Path(folder), [CAMERA], 2, feed, chunks=True)
            out: dict[int, list[list[float]]] = {}
            for cam in (0, 1):
                names = color_names(recording, str(cam))
                self.assertEqual(names, [files(recording, k, cam).picture(COLOR_TRACK).name for k in range(len(names))])
                for chunk in range(len(names)):
                    path = files(recording, chunk, cam)
                    captured = times(path)
                    self.assertEqual(stream_frames(path.picture(COLOR_TRACK)), len(captured))
                    out.setdefault(cam, []).append(captured)
            return out

    def test_a_stop_before_every_camera_has_a_capture_after_the_split_drops_it(self) -> None:
        chunks = self.chunks(split_then_stop([1], 0))
        self.assertEqual(len(chunks[0]), 1)
        self.assertEqual(len(chunks[1]), 1)
        self.assertEqual(len(chunks[0][0]), SPLIT)
        self.assertEqual(len(chunks[1][0]), SPLIT + 1)

    def test_the_cameras_are_cut_together_once_each_has_a_capture_after_the_split(self) -> None:
        more: int = 10
        chunks = self.chunks(split_then_stop([0, 1], more))
        for cam in (0, 1):
            self.assertEqual(len(chunks[cam]), 2, cam)
            self.assertEqual(len(chunks[cam][0]), SPLIT)
            self.assertEqual(len(chunks[cam][1]), 1 + more)
            self.assertAlmostEqual(chunks[cam][1][0], 100.0 + SPLIT / FPS)


if __name__ == '__main__':
    unittest.main()
