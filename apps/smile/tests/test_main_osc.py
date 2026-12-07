"""Tests for what the app sends to the Max patch every frame and for the settings tree the Audio
tab is built from (no camera, no GL, no ComfyUI: the callback runs on a stand-in for the app)."""

import logging
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from apps.smile.board import OnlineCell, RenderBoard
from apps.smile.main import SmileMain
from apps.smile.player import OnlineCellMode
from modules.camera import CameraFrame, FrameType
from apps.smile.settings import Settings
from modules.inout import OscSenderSettings
from apps.smile.sequence import SequenceMessage, SequenceType
from modules.settings import SettingsStore


class TestAudioTree(unittest.TestCase):
    def test_osc_lives_under_audio(self):
        settings = Settings().setup
        self.assertIsInstance(settings.audio.osc, OscSenderSettings)
        self.assertNotIn('osc', settings.children)
        self.assertIn('osc', settings.to_dict()['audio'])

    def test_every_setup_file_in_the_repo_loads_without_a_warning(self):
        # a setup file with the OSC block still at the root would log 'ignoring unknown key'
        store = SettingsStore('apps/smile/data/settings')
        names = store.scan('setup')
        self.assertTrue(names)
        for name in names:
            with self.subTest(setup=name), self.assertNoLogs('modules.settings', logging.WARNING):
                self.assertTrue(store.load(Settings(), 'setup', name))


class TestMaxControls(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()
        self.app = SimpleNamespace(
            settings=self.settings, generator=mock.Mock(ready=True),
            # a Mock attribute is truthy: the camera must really not be stalled
            camera=SimpleNamespace(frame=lambda: CameraFrame(0, FrameType.VIDEO, np.zeros((4, 4, 3), np.uint8), 0.0, straightened=True),
                                   stalled=False, next_image=mock.Mock()),
            render=mock.Mock(), board=RenderBoard(), lights=mock.Mock(), face=mock.Mock(), save=mock.Mock(), sequencer=mock.Mock(),
            music_map=mock.Mock(get_music_id=lambda: '0001'), osc=mock.Mock(), laughter_test=mock.Mock(),
            _limit_visitor=lambda seq, now: None,
            _style_picked=False, _judging=False, _visitor_start=None, _saving=False, _grin_saved=False,
            _face_seen=0.0, credit_scroller=mock.Mock(), online=mock.Mock(showing=False, connected=False, pass_value=''), clip_player=mock.Mock())
        self.app._online_cell = lambda: SmileMain._online_cell(self.app)

    def frame(self) -> dict:
        """One sequencer frame: what went to the OSC sender, by address."""
        self.app.osc.submit.reset_mock()
        SmileMain.sequence_callback(self.app, SequenceMessage(SequenceType.CAMERA_EMPTY, 0.0, timestamp=time.perf_counter()))
        return {c.args[0]: c.args[1] for c in self.app.osc.submit.call_args_list}

    def name_held(self, sequence_type: SequenceType = SequenceType.CAMERA_EMPTY) -> bool:
        """One sequencer frame: whether the scrolling name was held back in it."""
        SmileMain.sequence_callback(self.app, SequenceMessage(sequence_type, 0.0, timestamp=time.perf_counter()))
        return self.app.credit_scroller.update.call_args.args[1]

    def test_the_name_waits_the_idle_time_after_the_last_qualifying_face(self):
        self.settings.setup.render.credit_scroll_idle = 120.0
        self.app._face_seen = time.perf_counter() - 121.0
        self.assertFalse(self.name_held())
        SmileMain.face_callback(self.app, SimpleNamespace(qualified=False, timestamp=time.perf_counter()))
        self.assertFalse(self.name_held())                  # a rejected face is nobody
        SmileMain.face_callback(self.app, SimpleNamespace(qualified=True, timestamp=time.perf_counter()))
        self.assertTrue(self.name_held())
        self.app._face_seen = time.perf_counter() - 119.0
        self.assertTrue(self.name_held())
        self.app._face_seen = time.perf_counter() - 121.0
        self.assertFalse(self.name_held())

    def test_a_visitor_holds_the_name_back_and_the_camera_view_starts_the_count(self):
        self.app._face_seen = time.perf_counter() - 121.0
        self.assertTrue(self.name_held(SequenceType.DIFFUSION))
        self.assertTrue(self.name_held(SequenceType.CAMERA_EMPTY))

    def test_the_laughter_test_holds_the_name_back(self):
        self.app._face_seen = time.perf_counter() - 121.0
        self.settings.setup.audio.laughter_test = True
        self.assertTrue(self.name_held())

    def test_the_panel_controls_go_out_every_frame_in_max_units(self):
        sent = self.frame()
        self.assertEqual(sent['/sound'], 1)
        self.assertEqual(sent['/music_volume'], 0.0)
        self.assertEqual(sent['/laughter'], 1)
        self.assertEqual(sent['/laughter_volume'], 0.0)
        self.assertEqual(sent['/laughter_offset'], 0.0)
        audio = self.settings.setup.audio
        audio.sound, audio.laughter = False, False
        audio.music_volume, audio.laughter_volume, audio.laughter_offset = -12.0, -6.0, -90.0
        sent = self.frame()
        self.assertEqual((sent['/sound'], sent['/laughter']), (0, 0))
        self.assertEqual((sent['/music_volume'], sent['/laughter_volume']), (-12.0, -6.0))
        self.assertEqual(sent['/laughter_offset'], -90.0)

    def test_the_switches_go_out_as_ints_and_the_levels_as_floats(self):
        # True == 1, so the values alone would pass a bool, which python-osc sends as OSC True
        sent = self.frame()
        for address in ('/sound', '/laughter', '/laughter_test'):
            self.assertIs(type(sent[address]), int, address)
        for address in ('/music_volume', '/laughter_volume', '/laughter_offset'):
            self.assertIs(type(sent[address]), float, address)

    def test_nothing_goes_out_while_osc_is_off(self):
        self.settings.setup.audio.osc.enabled = False
        self.assertEqual(self.frame(), {})

    def test_the_laughter_test_runs_every_frame_holds_new_visitors_and_tells_max(self):
        sent = self.frame()
        self.app.laughter_test.update.assert_called_once()
        self.assertFalse(self.app.sequencer.blocked)
        self.assertEqual((sent['/laughter_test'], sent['/laughter']), (0, 1))
        self.settings.setup.audio.laughter_test = True
        sent = self.frame()
        self.assertTrue(self.app.sequencer.blocked)
        self.assertEqual((sent['/laughter_test'], sent['/laughter']), (1, 1))    # the panel's switch is untouched
        self.settings.setup.audio.laughter_test = False
        sent = self.frame()
        self.assertFalse(self.app.sequencer.blocked)
        self.assertEqual(sent['/laughter_test'], 0)

    def test_the_test_bang_goes_to_max_with_the_screen_and_the_sample(self):
        SmileMain._test_bang(self.app, 3, 1)
        self.app.osc.submit.assert_called_once_with('/test_bang', (3, 1))

    def test_the_online_cell_follows_the_screen_setting_the_link_and_the_turn(self):
        online = self.settings.setup.online
        online.enabled, online.screen = True, 27        # screen 27: wall 1, unit 1 output 3, cell 12
        self.app.online.connected = False
        board: RenderBoard = self.app.board
        self.frame()
        self.assertIsNone(self.app.clip_player.online_cell)
        self.assertIsNone(board.get_online_cell())                      # a clip like any cell
        self.app.online.connected = True
        self.frame()
        self.assertIsNone(self.app.clip_player.online_cell)             # connected, but no pass from the relay yet: no code
        self.assertIsNone(board.get_online_cell())
        self.app.online.pass_value = 'abc'
        self.frame()
        self.assertEqual(self.app.clip_player.online_cell, 24 + 12)     # the clip player's cells count over both walls
        self.assertEqual(board.get_online_cell(), OnlineCell(1, 12, OnlineCellMode.QR, 'http://127.0.0.1:8800/?pass=abc'))
        self.app.online.showing = True
        online.page = ' https://smile.example/ '
        self.frame()
        self.assertEqual(board.get_online_cell(), OnlineCell(1, 12, OnlineCellMode.SCREEN, 'https://smile.example/?pass=abc'))
        online.screen = 0
        self.frame()
        self.assertIsNone(self.app.clip_player.online_cell)
        self.assertIsNone(board.get_online_cell())


if __name__ == '__main__':
    unittest.main()
