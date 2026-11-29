"""The pose recorder: a cut divides its entries by their capture time, late ones included; it records alone, by its
buttons, and called by another recorder."""

import tempfile
import time
import unittest
from pathlib import Path

from modules.pose.features import Points2D
from modules.pose.recorder import PoseRecorder, PoseRecorderSettings, read_chunk

from ._builders import frame, skeleton


class PoseRecorderTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = PoseRecorderSettings()
        self.folder = self.root / 'take'
        self.called = False
        self.recorder = PoseRecorder(self.settings, data_path=tmp.name, called=lambda: self.called)
        self.addCleanup(self.recorder.close)

    def pose(self, *captures: float) -> None:
        """An entry of one pose per capture time, each its own track; none for an entry without poses."""
        self.recorder.submit_frames(0, {i: frame(i, t, cam_id=i, features={Points2D: skeleton()}) for i, t in enumerate(captures)})

    def captures(self, folder: Path | None = None) -> list[list[float]]:
        """Track 0's capture times in each chunk, by the chunk's number in its file's name."""
        chunks = [read_chunk(path) for path in sorted((folder or self.folder).glob('pose_*.h5'))]
        return [[float(t) for t in chunk['tracks'][0]['capture_timestamps'] if t == t] if 0 in chunk['tracks'] else [] for chunk in chunks]

    # ── Called by another recorder ───────────────────────────────────────

    def test_a_cut_takes_the_entries_captured_up_to_it_the_late_ones_included(self) -> None:
        self.recorder.start(self.folder)
        self.pose(10.0)
        self.pose(10.1)
        self.recorder.cut(10.2)
        self.pose(10.15)                # come after the cut, captured before it
        self.pose(10.2)                 # at it
        self.pose(10.3)
        self.recorder.stop()
        self.assertEqual(self.captures(), [[10.0, 10.1, 10.15, 10.2], [10.3]])

    def test_a_cut_told_late_divides_what_came_before_it(self) -> None:
        self.recorder.start(self.folder)
        for t in (10.0, 10.1, 10.2, 10.3):
            self.pose(t)
        self.recorder.cut(10.1)
        self.recorder.stop()
        self.assertEqual(self.captures(), [[10.0, 10.1], [10.2, 10.3]])

    def test_an_entry_goes_by_its_newest_pose(self) -> None:
        self.recorder.start(self.folder)
        self.pose(10.0, 10.02, 10.01)
        self.pose(10.1, 10.12, 10.11)   # a camera of this set was captured after the cut
        self.recorder.cut(10.11)
        self.recorder.stop()
        self.assertEqual(self.captures(), [[10.0], [10.1]])

    def test_a_chunk_is_written_once_an_entry_after_its_cut_came(self) -> None:
        self.recorder.start(self.folder)
        self.pose(10.0)
        self.recorder.cut(10.1)
        self.pose(10.2)
        deadline = time.perf_counter() + 5.0
        while not (self.folder / 'pose_000.h5').exists() and time.perf_counter() < deadline:
            time.sleep(0.01)
        self.assertTrue((self.folder / 'pose_000.h5').exists())

    def test_two_cuts_and_one_with_no_entry_after_it(self) -> None:
        self.recorder.start(self.folder)
        self.pose(10.0)
        self.recorder.cut(10.1)
        self.recorder.cut(10.2)         # nobody between the two: no file, and the number goes on
        self.pose(10.3)
        self.recorder.cut(10.4)
        self.recorder.stop()
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ['pose_000.h5', 'pose_002.h5'])
        self.assertEqual(self.captures(), [[10.0], [10.3]])

    def test_entries_without_poses_go_by_when_they_came(self) -> None:
        now = time.perf_counter()
        self.recorder.start(self.folder)
        self.pose(now)
        self.pose()
        self.recorder.cut(time.perf_counter())
        time.sleep(0.02)
        self.pose()
        self.pose(time.perf_counter())
        self.recorder.stop()
        chunks = [read_chunk(path) for path in sorted(self.folder.glob('pose_*.h5'))]
        self.assertEqual([len(chunk['timestamps']) for chunk in chunks], [2, 2])

    def test_a_chunk_keeps_its_start_and_its_number(self) -> None:
        before = time.perf_counter()
        self.recorder.start(self.folder)
        self.pose(before)
        self.recorder.cut(before + 1.0)
        self.pose(before + 2.0)
        self.recorder.stop()
        chunks = [read_chunk(path) for path in sorted(self.folder.glob('pose_*.h5'))]
        self.assertEqual([chunk['chunk_index'] for chunk in chunks], [0, 1])
        start = chunks[0]['recording_start']
        self.assertTrue(before <= start <= time.perf_counter())
        self.assertEqual([chunk['recording_start'] for chunk in chunks], [start, start])
        self.assertEqual([chunk['chunk_start'] for chunk in chunks], [start, before + 1.0])

    def test_called_its_buttons_do_nothing(self) -> None:
        self.called = True
        self.settings.start = True
        self.assertFalse(self.settings.recording)
        self.recorder.start(self.folder)
        self.assertTrue(self.settings.recording)
        self.pose(10.0)
        PoseRecorderSettings.split.fire(self.settings)
        self.settings.stop = True
        self.assertTrue(self.settings.recording)
        self.pose(10.1)
        self.recorder.stop()
        self.assertFalse(self.settings.recording)
        self.assertEqual(self.captures(), [[10.0, 10.1]])
        self.assertEqual([p.name for p in self.root.iterdir()], ['take'])

    def test_switched_off_it_is_not_started(self) -> None:
        self.settings.enabled = False
        self.recorder.start(self.folder)
        self.assertFalse(self.settings.recording)
        self.assertFalse(self.folder.exists())

    # ── Alone ────────────────────────────────────────────────────────────

    def own_folder(self) -> Path:
        folders = list((self.root / self.settings.output_path).iterdir())
        self.assertEqual(len(folders), 1)
        return folders[0]

    def test_alone_a_split_cuts_after_the_newest_capture_seen(self) -> None:
        self.settings.start = True
        self.pose(10.0)
        self.pose(10.1)
        PoseRecorderSettings.split.fire(self.settings)
        self.pose(10.2)
        self.settings.stop = True
        self.assertFalse(self.settings.recording)
        self.assertEqual(self.captures(self.own_folder()), [[10.0, 10.1], [10.2]])

    def test_the_caller_that_started_a_recording_cuts_and_stops_it(self) -> None:
        self.settings.start = True
        self.pose(10.0)
        with self.assertLogs('modules.pose.recorder.pose_recorder', 'WARNING'):
            self.recorder.start(self.folder)
        self.recorder.cut(10.0)
        self.recorder.stop()
        self.assertTrue(self.settings.recording)
        self.pose(10.1)
        self.settings.stop = True
        self.assertEqual(self.captures(self.own_folder()), [[10.0, 10.1]])

    def test_close_writes_the_running_chunk_and_lets_go_of_the_settings(self) -> None:
        self.settings.start = True
        self.pose(1.0)
        self.recorder.close()
        self.assertFalse(self.settings.recording)
        self.assertEqual(len(list(self.root.rglob('pose_*.h5'))), 1)
        self.settings.start = True                          # nobody listens any more
        self.assertFalse(self.settings.recording)
        self.own_folder()                                   # no second recording's folder

    def test_switched_off_a_recording_ends(self) -> None:
        self.recorder.start(self.folder)
        self.pose(10.0)
        self.settings.enabled = False
        self.assertFalse(self.settings.recording)
        self.assertEqual(self.captures(), [[10.0]])


if __name__ == "__main__":
    unittest.main()
