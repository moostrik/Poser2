"""`PoseTrackCodec`: an image set's poses through its encode, one sample per camera, and back through its decode as the
camera's poses, as a recording keeps them (CSV)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.camera import CameraPoses
from modules.perception import POSES_TRACK, PoseTrackCodec
from modules.pose import BBox, Frame, FrameDict, Points2D
from modules.recording import Capture, ChunkFiles, ChunkWriter, LineSample, SourceFrame, read_captures, read_line_track
from modules.utils import Rect

BOX: Rect = Rect(0.1, 0.2, 0.3, 0.4)
POINTS: np.ndarray = np.tile(np.array([[0.25, 0.5, 0.9]], dtype=np.float32), (17, 1))


def pose(track_id: int, cam_id: int, timestamp: float, points: bool = True) -> Frame:
    features: dict = {BBox: BBox.from_rect(BOX)}
    if points:
        features[Points2D] = Points2D(values=POINTS[:, :2].copy(), scores=POINTS[:, 2].copy())
    return Frame(track_id=track_id, cam_id=cam_id, timestamp=timestamp, features=features)


def played(codec: PoseTrackCodec, frames: FrameDict, timestamps: dict[int, float], cam_id: int, played_at: float) -> Capture:
    """The set through the codec, camera `cam_id`'s sample written to a chunk's files and read back, played at
    `played_at`."""
    [sample] = [s for s in codec.samples((frames, timestamps)) if s.cam_id == cam_id]
    with tempfile.TemporaryDirectory() as folder:
        files = ChunkFiles(Path(folder), cam_id, 0)
        writer = ChunkWriter(files, 60.0, codec.headers)
        writer.write(sample.timestamp, {name: rows for name, rows in codec.encode(sample).items() if isinstance(rows, list)},
                     {POSES_TRACK: 0.05}, {})
        writer.close()
        [line] = read_captures(files).lines
        track = read_line_track(files, codec.headers[0])
        assert track is not None
        played_sample: LineSample | None = track.sample(line)
    assert played_sample is not None
    return Capture(cam_id, played_at, SourceFrame(0, 0), {}, {}, {POSES_TRACK: played_sample}, {})


class PoseTrackCodecTest(unittest.TestCase):
    def test_one_sample_per_camera_of_the_set_none_for_a_set_not_run(self) -> None:
        codec = PoseTrackCodec()
        samples = codec.samples(({3: pose(3, 0, 2.0)}, {0: 2.0, 1: 2.003}))
        self.assertEqual([(s.cam_id, s.timestamp, s.tracks) for s in samples], [(0, 2.0, (POSES_TRACK,)), (1, 2.003, (POSES_TRACK,))])
        self.assertEqual(codec.samples((None, {0: 2.0})), [])

    def test_the_poses_come_back_in_the_frame_stamped_with_the_capture(self) -> None:
        codec = PoseTrackCodec()
        [poses] = codec.decode(played(codec, {3: pose(3, 0, 2.0)}, {0: 2.0}, 0, 50.0))
        self.assertIsInstance(poses, CameraPoses)
        self.assertEqual((poses.cam_id, poses.timestamp, poses.straightened), (0, 50.0, True))
        [back] = poses.poses
        assert back.box is not None
        self.assertEqual(back.track_id, 3)
        np.testing.assert_array_almost_equal([back.box.x, back.box.y, back.box.width, back.box.height], [BOX.x, BOX.y, BOX.width, BOX.height])
        np.testing.assert_array_almost_equal(back.keypoints[:, 0], np.full(17, BOX.x + 0.25 * BOX.width))
        np.testing.assert_array_almost_equal(back.keypoints[:, 1], np.full(17, BOX.y + 0.5 * BOX.height))
        np.testing.assert_array_almost_equal(back.keypoints[:, 2], np.full(17, 0.9))

    def test_a_pose_without_points_comes_back_with_nan_points(self) -> None:
        codec = PoseTrackCodec()
        [poses] = codec.decode(played(codec, {1: pose(1, 0, 2.0, points=False)}, {0: 2.0}, 0, 3.0))
        [back] = poses.poses
        self.assertTrue(np.isnan(back.keypoints[:, :2]).all())

    def test_a_camera_of_the_set_with_nobody_in_it_plays_empty_poses(self) -> None:
        codec = PoseTrackCodec()
        [poses] = codec.decode(played(codec, {3: pose(3, 0, 2.0)}, {0: 2.0, 1: 2.003}, 1, 3.0))
        self.assertEqual((poses.cam_id, poses.poses), (1, []))

    def test_a_capture_without_poses_plays_none(self) -> None:
        self.assertEqual(PoseTrackCodec().decode(Capture(0, 1.0, SourceFrame(0, 0), {}, {}, {}, {})), [])


if __name__ == '__main__':
    unittest.main()
