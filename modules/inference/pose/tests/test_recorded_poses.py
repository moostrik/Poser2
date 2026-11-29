"""The recorded poses: the RAW stage's poses as the recorder keeps them, and `RecordedPoses` playing them back in
place of the pose model, after their latency, by track_id; without a GPU."""

import time
import unittest

import numpy as np

from modules.camera import ClipFrame, FrameType, SourceFrame
from modules.recording import FrameMetadata, Track
from modules.inference import RecordedPoses
from modules.inference.tests.wait import wait_for
from modules.pose import BBox, Frame, FrameDict, FrameDictCallbackMixin, Points2D
from modules.utils import Rect

POINTS: np.ndarray = np.column_stack((np.linspace(0.1, 0.9, 17), np.full(17, 0.5), np.full(17, 0.8))).astype(np.float32)
BOX: np.ndarray = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)


def pose(track_id: int, timestamp: float, with_points: bool = False) -> Frame:
    features: dict = {BBox: BBox.from_rect(Rect(0.5, 0.5, 0.2, 0.2))}
    if with_points:
        features[Points2D] = Points2D(values=POINTS[:, :2].copy(), scores=POINTS[:, 2].copy())
    return Frame(track_id=track_id, cam_id=0, timestamp=timestamp, features=features)


CROPS: dict = {}        # the crops the crop step hands on with its poses; the fake model does not read them


class FakePoseSettings:
    enabled: bool = False


class FakePose(FrameDictCallbackMixin):
    """The pose model without a GPU, off: its runs are counted."""
    def __init__(self) -> None:
        super().__init__()
        self.settings: FakePoseSettings = FakePoseSettings()
        self.model_runs: int = 0

    def submit(self, frames: FrameDict, crops: dict) -> None:
        self.model_runs += 1

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def reset(self) -> None: ...


class FakeFeed:
    """The player as the recorded poses see it: whether a camera's frames play the poses track."""
    def __init__(self) -> None:
        self.playing: bool = True

    def plays(self, cam_id: int, track: Track) -> bool:
        return self.playing and track == Track.POSES


class RecordedPosesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = FakeFeed()
        self.inference = FakePose()
        self.node = RecordedPoses(self.feed, self.inference)   # pyright: ignore[reportArgumentType]
        self.played: list[tuple[float, FrameDict]] = []
        self.node.add_frames_callback(lambda frames: self.played.append((time.perf_counter(), frames)))
        self.node.start()

    def tearDown(self) -> None:
        self.node.stop()

    def clip(self, captured: float, recorded: float, poses: dict | None, latency: float = 0.03) -> None:
        self.node.set_clip_frame(ClipFrame(0, FrameType.VIDEO, np.zeros(1), None, FrameMetadata(recorded, poses=poses, pose_latency=latency), captured,
                                          None, SourceFrame(0, 0)))

    def test_the_recorded_box_and_points_play_after_their_latency(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)})
        self.node.submit({3: pose(3, captured)}, CROPS)
        self.assertTrue(wait_for(lambda: self.played))
        came, frames = self.played[0]
        self.assertGreaterEqual(came, captured + 0.029)
        rect = frames[3][BBox].to_rect()
        np.testing.assert_array_almost_equal([rect.x, rect.y, rect.width, rect.height], BOX)
        np.testing.assert_array_almost_equal(frames[3][Points2D].values, POINTS[:, :2])
        self.assertEqual(self.inference.model_runs, 0)                                    # no model

    def test_the_poses_go_out_at_their_moment_not_on_the_timer_tick(self) -> None:
        for latency in (0.001, 0.018):
            self.played.clear()
            captured = time.perf_counter()
            self.clip(captured, 10.0, {3: (BOX, POINTS)}, latency)
            self.node.submit({3: pose(3, captured)}, CROPS)
            self.assertTrue(wait_for(lambda: self.played))
            late = self.played[0][0] - (captured + latency)
            self.assertGreaterEqual(late, 0.0)
            self.assertLess(late, 0.003, f'{latency * 1000:.0f} ms latency came {late * 1000:.1f} ms late')

    def test_a_track_id_the_recording_has_not_goes_on_without_points_and_is_counted(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 0.0)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING') as logs:
            self.node.submit({3: pose(3, captured), 4: pose(4, captured)}, CROPS)
            self.assertTrue(wait_for(lambda: self.played))
        self.assertFalse(np.any(self.played[0][1][4][Points2D].scores > 0.0))
        self.assertIn('poses without their track_id: 1 dropped', logs.output[0])

    def test_a_frame_without_recorded_poses_sends_none(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, None, 0.0)
        self.node.submit({3: pose(3, captured)}, CROPS)
        time.sleep(0.05)
        self.assertEqual(self.played, [])

    def test_a_jump_drops_what_waits(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 0.2)
        self.node.submit({3: pose(3, captured)}, CROPS)
        self.node.clear_waiting()                                   # the player's jump: a loop
        self.clip(captured + 0.01, 2.0, {3: (BOX, POINTS)}, 0.0)
        self.node.submit({3: pose(3, captured + 0.01)}, CROPS)
        self.assertTrue(wait_for(lambda: self.played))
        time.sleep(0.25)
        self.assertEqual([frames[3].timestamp for _, frames in self.played], [captured + 0.01])

    def test_with_the_pose_model_on_it_runs_over_the_recorded_poses(self) -> None:
        self.inference.settings.enabled = True
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 0.0)
        self.node.submit({3: pose(3, captured)}, CROPS)
        self.assertEqual(self.inference.model_runs, 1)
        self.assertFalse(self.node.plays(0))

    def test_without_the_poses_track_the_pose_model_runs_and_its_poses_go_on(self) -> None:
        self.feed.playing = False
        self.node.submit({3: pose(3, 1.0)}, CROPS)
        self.assertEqual(self.inference.model_runs, 1)
        self.inference._notify_frames_callbacks({3: pose(3, 1.0, with_points=True)})
        self.assertEqual(len(self.played), 1)


if __name__ == '__main__':
    unittest.main()
