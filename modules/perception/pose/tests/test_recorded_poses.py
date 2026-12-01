"""The recorded poses: the RAW stage's poses as the recorder keeps them, and `RecordedPoses` playing them back in
order, after their latency, by track_id, and saying which frames are cut; without a GPU."""

import time
import unittest

import numpy as np

from modules.camera import ClipFrame, FrameType, SourceFrame
from modules.recording import FrameMetadata, Track
from modules.perception import RecordedPoses
from modules.perception.tests.wait import wait_for
from modules.pose import BBox, Frame, FrameDict, Points2D
from modules.utils import Rect

POINTS: np.ndarray = np.column_stack((np.linspace(0.1, 0.9, 17), np.full(17, 0.5), np.full(17, 0.8))).astype(np.float32)
BOX: np.ndarray = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)


def pose(track_id: int, timestamp: float, with_points: bool = False) -> Frame:
    features: dict = {BBox: BBox.from_rect(Rect(0.5, 0.5, 0.2, 0.2))}
    if with_points:
        features[Points2D] = Points2D(values=POINTS[:, :2].copy(), scores=POINTS[:, 2].copy())
    return Frame(track_id=track_id, cam_id=0, timestamp=timestamp, features=features)


CROPS: dict = {}        # the crops the crop step hands on with its poses; they are not read


class FakeFeed:
    """The player as the recorded poses see it: whether a camera's frames play the poses track."""
    def __init__(self) -> None:
        self.playing: bool = True

    def plays(self, cam_id: int, track: Track) -> bool:
        return self.playing and track == Track.POSES


class RecordedPosesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = FakeFeed()
        self.node = RecordedPoses(self.feed)
        self.played: list[tuple[float, FrameDict]] = []
        self.timestamps: list[dict[int, float]] = []

        def on_set(frames: FrameDict, timestamps: dict[int, float]) -> None:
            self.timestamps.append(timestamps)
            self.played.append((time.perf_counter(), frames))
        self.node.add_pose_set_callback(on_set)
        self.node.start()

    def tearDown(self) -> None:
        self.node.stop()

    def clip(self, captured: float, recorded: float, poses: dict | None, latency: float | None = 0.03) -> None:
        self.node.set_clip_frame(ClipFrame(0, FrameType.VIDEO, np.zeros(1), None, FrameMetadata(recorded, poses=poses, pose_latency=latency), captured,
                                          None, SourceFrame(0, 0)))

    def test_the_recorded_box_and_points_play_after_their_latency(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)})
        self.node.submit({3: pose(3, captured)}, CROPS, {0: captured})
        self.assertTrue(wait_for(lambda: self.played))
        came, frames = self.played[0]
        self.assertGreaterEqual(came, captured + 0.029)
        rect = frames[3][BBox].to_rect()
        np.testing.assert_array_almost_equal([rect.x, rect.y, rect.width, rect.height], BOX)
        np.testing.assert_array_almost_equal(frames[3][Points2D].values, POINTS[:, :2])

    def test_the_poses_go_out_at_their_moment_not_on_the_timer_tick(self) -> None:
        for latency in (0.001, 0.018):
            self.played.clear()
            captured = time.perf_counter()
            self.clip(captured, 10.0, {3: (BOX, POINTS)}, latency)
            self.node.submit({3: pose(3, captured)}, CROPS, {0: captured})
            self.assertTrue(wait_for(lambda: self.played))
            late = self.played[0][0] - (captured + latency)
            self.assertGreaterEqual(late, 0.0)
            self.assertLess(late, 0.003, f'{latency * 1000:.0f} ms latency came {late * 1000:.1f} ms late')

    def test_a_track_id_the_recording_has_not_goes_on_without_points_and_is_counted(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 0.0)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING') as logs:
            self.node.submit({3: pose(3, captured), 4: pose(4, captured)}, CROPS, {0: captured})
            self.assertTrue(wait_for(lambda: self.played))
        self.assertFalse(np.any(self.played[0][1][4][Points2D].scores > 0.0))
        self.assertIn('poses without their track_id: 1 dropped', logs.output[0])

    def test_a_pose_recorded_without_points_or_box_goes_on_with_nan_and_no_score(self) -> None:
        captured = time.perf_counter()
        missing = np.column_stack((np.full((17, 2), np.nan), np.zeros(17))).astype(np.float32)
        self.clip(captured, 10.0, {3: (np.full(4, np.nan, np.float32), missing)}, 0.0)
        self.node.submit({3: pose(3, captured, with_points=True)}, CROPS, {0: time.perf_counter()})
        self.assertTrue(wait_for(lambda: self.played))
        frame = self.played[0][1][3]
        self.assertTrue(np.isnan(frame[Points2D].values).all() and not frame[Points2D].scores.any())
        self.assertEqual((frame[BBox].valid_count, float(frame[BBox].scores.max())), (0, 0.0))

    def test_without_the_poses_track_the_players_go_on_with_nan_points(self) -> None:
        self.feed.playing = False
        self.node.submit({3: pose(3, time.perf_counter(), with_points=True)}, CROPS, {0: time.perf_counter()})
        self.assertTrue(wait_for(lambda: self.played))
        self.assertTrue(np.isnan(self.played[0][1][3][Points2D].values).all())
        self.assertFalse(self.node.plays(0))

    def test_an_empty_entry_is_an_empty_set_which_ends_the_player(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {}, 0.0)
        self.node.submit({3: pose(3, captured)}, CROPS, {0: captured})
        self.assertTrue(wait_for(lambda: self.played))
        self.assertEqual(self.played[0][1], {})

    def test_the_frames_with_a_poses_entry_are_cut(self) -> None:
        self.clip(1.0, 10.0, {3: (BOX, POINTS)})
        self.clip(2.0, 11.0, {})
        self.clip(3.0, 12.0, None)
        self.assertEqual([self.node.cuts(0, t) for t in (1.0, 2.0, 3.0, 4.0)], [True, True, False, False])

    def test_every_frame_of_a_chunk_without_poses_is_cut(self) -> None:
        self.feed.playing = False
        self.clip(1.0, 10.0, None)
        self.assertEqual([self.node.cuts(0, t) for t in (1.0, 4.0)], [True, True])

    def test_an_empty_set_and_a_frame_without_a_latency_go_on_in_capture_order(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 0.05)
        self.clip(captured + 0.001, 10.02, {3: (BOX, POINTS)}, None)
        self.node.submit({3: pose(3, captured)}, CROPS, {0: captured})
        self.node.submit({}, CROPS, {0: captured + 0.0005})
        self.node.submit({3: pose(3, captured + 0.001)}, CROPS, {0: captured + 0.001})
        self.assertTrue(wait_for(lambda: len(self.played) == 3))
        self.assertEqual([[f.timestamp for f in frames.values()] for _, frames in self.played], [[captured], [], [captured + 0.001]])
        self.assertTrue(all(came >= captured + 0.05 for came, _ in self.played))
        self.assertEqual(self.timestamps, [{0: captured}, {0: captured + 0.0005}, {0: captured + 0.001}])

    def test_a_jump_drops_what_waits(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 0.2)
        self.node.submit({3: pose(3, captured)}, CROPS, {0: captured})
        self.node.clear_waiting()                                   # the player's jump: a loop
        self.clip(captured + 0.01, 2.0, {3: (BOX, POINTS)}, 0.0)
        self.node.submit({3: pose(3, captured + 0.01)}, CROPS, {0: captured + 0.01})
        self.assertTrue(wait_for(lambda: self.played))
        time.sleep(0.25)
        self.assertEqual([frames[3].timestamp for _, frames in self.played], [captured + 0.01])

    def test_a_jump_starts_the_order_anew(self) -> None:
        captured = time.perf_counter()
        self.clip(captured, 10.0, {3: (BOX, POINTS)}, 5.0)
        self.node.submit({3: pose(3, captured)}, CROPS, {0: captured})
        self.node.clear_waiting()
        self.clip(captured + 0.01, 2.0, {3: (BOX, POINTS)}, 0.0)
        self.node.submit({3: pose(3, captured + 0.01)}, CROPS, {0: captured + 0.01})
        self.assertTrue(wait_for(lambda: self.played, 1.0))


if __name__ == '__main__':
    unittest.main()
