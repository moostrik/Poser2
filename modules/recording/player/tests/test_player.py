"""`Player`'s panel readouts: the playhead and the chunk at the frame shown, two timed chunks beside each other, and
back to 0 at a stop."""

import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules.recording import Track, Player, PlayerSettings
from modules.recording.player.recording_folder import FolderProbe, RecordingFolder, Timeline
from modules.recording.player.tests.test_frame_hand_over import FakeReaders


class ReadoutsTest(unittest.TestCase):
    def setUp(self) -> None:
        settings = PlayerSettings()
        settings.fps = 30.0
        self.player: Player = Player(settings)
        self.player.timeline = Timeline.of([30, 30], [0.0, 1.0])

    def show(self, chunk: int, frame_id: int) -> None:
        """Camera 0's frame of a chunk handed over, and the readouts updated at once."""
        for stream in (Track.VIDEO, Track.DEPTH):
            self.player.hand_over.submit_frame(0, stream, np.zeros(2), chunk, frame_id)
        self.player._gui_update_time = 0.0
        self.player._update_readouts()

    def test_the_playhead_stays_in_the_ending_chunk_while_the_next_is_followed(self) -> None:
        self.player.hand_over.start(FakeReaders(0, {0: [10.0 + i / 30.0 for i in range(30)]}))
        self.player.hand_over.follow(FakeReaders(1, {0: [11.0 + i / 30.0 for i in range(30)]}))
        self.player._set_play_chunk(1)          # as `_follow` sets it, while chunk 0's frames still go out
        self.show(0, 25)
        self.assertEqual(self.player.settings.current_chunk, 0)
        self.assertAlmostEqual(self.player.settings.playhead[0], 25 / 30.0)
        self.show(1, 2)
        self.assertEqual(self.player.settings.current_chunk, 1)
        self.assertAlmostEqual(self.player.settings.playhead[0], 32 / 30.0)

    def test_a_stop_puts_the_readouts_back_to_0(self) -> None:
        self.player.settings.playhead = [1.5, 2.0]
        self.player.settings.current_chunk = 1
        self.player.start()
        try:
            self.player.settings.stop = True
            deadline: float = time.perf_counter() + 2.0
            while self.player.settings.playhead[0] != 0.0 and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            self.player.stop()
        self.assertEqual(self.player.settings.playhead, [0.0, 2.0])
        self.assertEqual(self.player.settings.current_chunk, 0)

    def test_before_a_frame_is_shown_the_readouts_wait(self) -> None:
        self.player.hand_over.start(FakeReaders(0, {0: [10.0]}))
        self.player.settings.playhead = [7.0, 2.0]
        self.player._update_readouts()
        self.assertEqual(self.player.settings.playhead, [7.0, 2.0])


class TracksTest(unittest.TestCase):
    def test_the_picked_tracks_save_and_load_and_what_the_app_or_the_recording_says_is_not_saved(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.DEPTH, Track.TRACKLETS])
        settings.initialize()
        settings.tracks = [Track.VIDEO, Track.TRACKLETS]
        settings.held_tracks = [Track.VIDEO, Track.DEPTH]
        saved: dict = settings.to_dict()
        self.assertEqual(saved['tracks'], ['VIDEO', 'TRACKLETS'])
        self.assertNotIn('expected_tracks', saved)
        self.assertNotIn('held_tracks', saved)
        loaded = PlayerSettings()
        loaded.update_from_dict(saved)
        loaded.initialize()
        self.assertEqual(loaded.tracks, [Track.VIDEO, Track.TRACKLETS])

    def test_the_player_plays_the_app_s_tracks_the_panel_picked(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.TRACKLETS])
        settings.initialize()
        settings.tracks = [Track.POSES, Track.TRACKLETS, Track.VIDEO]
        player: Player = Player(settings)
        self.assertEqual(player._picked(), [Track.VIDEO, Track.TRACKLETS])     # POSES is not the app's


class MissingTracksTest(unittest.TestCase):
    """A folder that opens names the expected tracks it does not hold, in one warning."""

    def setUp(self) -> None:
        settings = PlayerSettings(expected_tracks=[Track.VIDEO, Track.DEPTH, Track.POSES])
        settings.initialize()
        self.player: Player = Player(settings)
        self.player.folders = {'take': RecordingFolder('take', Path('no such folder'), 0)}

    def open(self, held: set[Track]) -> None:
        with patch.object(RecordingFolder, 'probe', return_value=FolderProbe([30], held)):
            self.player._prepare_folder('take')

    def test_the_missing_tracks_are_named_in_one_warning_each_time_it_opens(self) -> None:
        for _ in range(2):
            with self.assertLogs('modules.recording.player.player', 'WARNING') as logs:
                self.open({Track.VIDEO})
            self.assertEqual([r.getMessage() for r in logs.records], ['take holds no DEPTH, POSES track'])

    def test_a_folder_with_every_expected_track_warns_of_none(self) -> None:
        with self.assertNoLogs('modules.recording.player.player', 'WARNING'):
            self.open({Track.VIDEO, Track.DEPTH, Track.POSES, Track.TRACKLETS})


if __name__ == '__main__':
    unittest.main()
