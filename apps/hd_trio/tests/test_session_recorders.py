"""The session: the sequencer and, with `record` on, one recording of its two recorders, the video's and the poses', in one
folder, cut at one time."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import CameraFrame, CameraTrackCodec, FrameType
from modules.pose import BBox, Frame, PoseRecorder, PoseRecorderSettings, configure_features, read_chunk
from modules.recording import ChunkFiles, Recorder, RecorderSettings, read_captures
from modules.utils import Rect

from apps.hd_trio.session import Session
from apps.hd_trio.settings import SessionGroup, Settings, HdTrioState, Stage
from apps.hd_trio.hd_trio_sequencer import HdTrioSequencer

CAMS: int = 3
FPS: float = 23.0


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class SessionRecordersTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        configure_features(CAMS)
        self.settings = Settings()
        self.settings.update_from_dict({'setup': {'num_cams': CAMS}})
        self.session: SessionGroup = self.settings.setup.sequencer.session
        self.session.video.video_encoder = video.Hardware.iGPU
        self.session.video.temp_path = str(self.root / 'temp')
        self.session.pose.stage = Stage.RAW
        self.camera_codec = CameraTrackCodec(depth=False)
        self.video_recorder = Recorder(self.session.video, CAMS, [self.camera_codec], data_path=str(self.root), chunks=self.session.video.chunks)
        self.pose_recorder = PoseRecorder(self.session.pose, data_path=str(self.root))
        self.states = self.settings.setup.sequencer.states
        self.states.states = [HdTrioState.WELCOME, HdTrioState.OUTRO]
        self.states.durations = [1.0 if state in (HdTrioState.WELCOME, HdTrioState.OUTRO) else 0.0 for state in HdTrioState]
        self.sequencer = HdTrioSequencer(self.states)
        self.sequencer.update(0.0)
        self.session_runner = Session(self.session, self.sequencer, self.video_recorder, self.pose_recorder)
        self.video_recorder.start()
        self.addCleanup(self.close)

    def close(self) -> None:
        self.session_runner.close()
        self.sequencer.stop()
        if self.video_recorder.is_alive():
            self.video_recorder.stop()
        self.pose_recorder.close()

    def wait(self, condition) -> bool:
        deadline = time.perf_counter() + 10.0
        while not condition() and time.perf_counter() < deadline:
            time.sleep(0.01)
        return condition()

    def folders(self) -> list[Path]:
        output = self.root / self.session.video.output_path
        return sorted(output.iterdir()) if output.is_dir() else []

    def video_set(self, t: float) -> None:
        for c in range(CAMS):
            self.video_recorder.submit(self.camera_codec, CameraFrame(c, FrameType.VIDEO, np.full((240, 320, 3), 80, np.uint8), t, arrival=t + 0.01,
                                                          straightened=True))
        time.sleep(0.005)

    def pose_set(self, t: float) -> None:
        self.pose_recorder.submit_frames(Stage.RAW, {c: Frame(c, c, t, features={BBox: BBox.from_rect(Rect(0.1, 0.2, 0.3, 0.4))})
                                                     for c in range(CAMS)})

    def pose_captures(self, folder: Path, chunk: int) -> list[float]:
        return [float(t) for t in read_chunk(folder / f'pose_{chunk:03d}.h5')['tracks'][0]['capture_timestamps']]

    def test_one_folder_and_one_cut(self) -> None:
        """Poses come two frames after their capture, so at the split the last two captures' have still to come: they
        are in the chunk before the cut, as their frames are."""
        times: list[float] = [100.0 + i / FPS for i in range(30)]
        self.session.name = 'group'
        SessionGroup.start.fire(self.session)
        self.assertTrue(self.wait(lambda: self.session.pose.recording))
        for i, t in enumerate(times):
            self.video_set(t)
            if i >= 2:
                self.pose_set(times[i - 2])
            if i == 14:
                SessionGroup.split.fire(self.session)       # after the capture of frame 14
        for t in times[-2:]:
            self.pose_set(t)
        SessionGroup.stop.fire(self.session)
        self.assertTrue(self.wait(lambda: not self.session.pose.recording))
        self.video_recorder.stop()

        folders = self.folders()
        self.assertEqual(len(folders), 1, folders)
        self.assertTrue(folders[0].name.endswith('_group'))
        names = sorted(p.name for p in folders[0].iterdir())
        self.assertEqual(names, sorted([f'{c}_{label}_{chunk:03d}.{suffix}' for c in range(CAMS) for chunk in (0, 1)
                                        for label, suffix in (('color', 'mp4'), ('captures', 'csv'), ('readings', 'csv'),
                                                              ('headers', 'json'))]
                                       + ['pose_000.h5', 'pose_001.h5']))
        for chunk, expected in ((0, times[:15]), (1, times[15:])):
            np.testing.assert_allclose([line.timestamp for line in read_captures(ChunkFiles(folders[0], 0, chunk)).lines], expected)
            np.testing.assert_allclose(self.pose_captures(folders[0], chunk), expected)

    def test_a_video_recorder_that_does_not_start_records_no_poses(self) -> None:
        with patch.object(self.video_recorder, '_open_recording', side_effect=OSError('no disk')), \
                self.assertLogs('modules.recording.recorder', 'ERROR'):
            SessionGroup.start.fire(self.session)
            self.assertTrue(self.wait(lambda: not self.session.video.recording))
        self.assertFalse(self.session.pose.recording)
        self.assertEqual(self.folders(), [])

    def test_the_pose_card_s_stop_leaves_the_session_s_recording_alone(self) -> None:
        SessionGroup.start.fire(self.session)
        self.assertTrue(self.wait(lambda: self.session.pose.recording))
        PoseRecorderSettings.stop.fire(self.session.pose)
        self.assertTrue(self.session.video.recording)
        self.assertTrue(self.session.pose.recording)
        SessionGroup.stop.fire(self.session)
        self.assertTrue(self.wait(lambda: not self.session.video.recording and not self.session.pose.recording))

    def test_the_pose_card_s_own_start_records_the_poses_alone(self) -> None:
        PoseRecorderSettings.start.fire(self.session.pose)
        self.assertTrue(self.session.pose.recording)
        self.assertFalse(self.session.video.recording)
        self.pose_set(100.0)
        PoseRecorderSettings.stop.fire(self.session.pose)
        self.assertFalse(self.session.pose.recording)
        folders = self.folders()
        self.assertEqual(len(folders), 1)
        self.assertEqual(sorted(p.name for p in folders[0].iterdir()), ['pose_000.h5'])

    def test_with_record_off_the_sequencer_runs_and_nothing_records(self) -> None:
        self.session.record = False
        SessionGroup.start.fire(self.session)
        self.sequencer.update(0.1)
        self.assertEqual(self.states.state, HdTrioState.WELCOME)
        self.assertFalse(self.session.video.recording)
        self.assertEqual(self.folders(), [])

    def test_the_lamp_shows_a_recording_started_by_the_recorder_s_own_button(self) -> None:
        RecorderSettings.start.fire(self.session.video)
        self.assertTrue(self.session.recording)
        RecorderSettings.stop.fire(self.session.video)
        self.assertFalse(self.session.recording)
        self.assertTrue(self.wait(lambda: not self.session.pose.recording))

    def test_the_session_starts_the_sequencer_and_its_stop_ends_it(self) -> None:
        SessionGroup.start.fire(self.session)
        self.sequencer.update(0.1)
        self.assertEqual(self.states.state, HdTrioState.WELCOME)
        SessionGroup.stop.fire(self.session)
        self.sequencer.update(0.2)
        self.assertEqual(self.states.state, HdTrioState.OUTRO)
        self.assertTrue(self.wait(lambda: not self.session.video.recording))

    def test_the_sequencer_s_end_ends_the_recording(self) -> None:
        """The session's start starts the sequencer; the sequencer's end ends the session and both recorders."""
        SessionGroup.start.fire(self.session)
        self.assertTrue(self.wait(lambda: self.session.pose.recording))
        self.video_set(100.0)
        self.pose_set(100.0)
        for tick in range(1, 30):
            self.sequencer.update(0.1 * tick)
        self.assertEqual(self.states.state, HdTrioState.OUTRO)
        self.assertTrue(self.wait(lambda: not self.session.video.recording and not self.session.pose.recording))


class SessionSplitTest(unittest.TestCase):
    def test_the_video_recorder_splits_every_10_seconds_by_default(self) -> None:
        self.assertEqual(Settings().setup.sequencer.session.video.chunks.split_seconds, 10.0)


if __name__ == '__main__':
    unittest.main()
