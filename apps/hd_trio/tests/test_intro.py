"""The intro figure: it plays in the intro states, stops on leaving them, and stops at the out marker."""

import unittest
from typing import cast
from unittest.mock import patch

from modules.pose import Frame, features
from modules.sequencer import SequencerState

from ..intro import Intro
from ..settings import Settings, HdTrioState, Stage

FOLDER: str = '20261208-005437_intro_2'


class FakePlayer:
    """The player's side the intro uses: what it was asked to play, and its loop callbacks to fire."""

    def __init__(self, *args, **kwargs) -> None:
        self.plays: list[tuple[bool, str]] = []
        self.loop_callbacks: list = []

    def add_loop_callback(self, callback) -> None:
        self.loop_callbacks.append(callback)

    def add_capture_callback(self, callback) -> None: ...
    def add_jump_callback(self, callback) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...

    def play(self, value: bool, name: str = '') -> None:
        self.plays.append((value, name))

    def loop(self) -> None:
        for callback in self.loop_callbacks:
            callback()


def state(value: HdTrioState) -> SequencerState:
    return SequencerState(value, 0.0, 0.0, False)


class IntroTest(unittest.TestCase):
    def setUp(self) -> None:
        features.configure_features(3)
        settings = Settings()
        self.settings = settings.setup.sequencer.intro
        self.settings.player.folder = FOLDER
        with patch('apps.hd_trio.intro.Player', FakePlayer):
            self.intro = Intro(self.settings, settings.setup.pose, 3, 3, 0.75, '')
        self.player: FakePlayer = cast(FakePlayer, self.intro._player)
        self.intro.start()
        self.addCleanup(self.intro.stop)

    def tick(self, value: HdTrioState, now: float = 0.0) -> None:
        self.intro.set_sequencer_state(state(value))
        self.intro.update(now)

    def test_it_plays_in_the_intro_states_and_stops_on_leaving_them(self) -> None:
        self.tick(HdTrioState.WELCOME)
        self.assertEqual(self.player.plays, [(False, '')])          # the folder the player loaded at its start stops
        self.tick(HdTrioState.WHITE_POSE)
        self.tick(HdTrioState.FLUID)
        self.tick(HdTrioState.ENJOY_IN)
        self.assertEqual(self.player.plays[1:], [(True, FOLDER)])
        self.tick(HdTrioState.ENJOY)
        self.assertEqual(self.player.plays[1:], [(True, FOLDER), (False, '')])

    def test_it_stops_at_the_out_marker(self) -> None:
        self.tick(HdTrioState.WELCOME)
        self.tick(HdTrioState.WHITE_POSE)
        self.player.loop()                                          # its start at the in marker
        self.tick(HdTrioState.WHITE_POSE)
        self.assertEqual(self.player.plays[1:], [(True, FOLDER)])
        self.player.loop()                                          # the out marker reached, back at the in marker
        self.tick(HdTrioState.FLUID)
        self.assertEqual(self.player.plays[1:], [(True, FOLDER), (False, '')])
        self.tick(HdTrioState.PRACTICE)
        self.assertEqual(self.player.plays[1:], [(True, FOLDER), (False, '')])     # once, not again

    def test_it_holds_no_frames_while_it_does_not_play(self) -> None:
        self.intro.frames.set_frames(Stage.SMOOTH, {0: Frame(0, 0, 1.0)})
        self.tick(HdTrioState.WELCOME)
        self.assertIsNone(self.intro.frames.get_frame(Stage.SMOOTH, 0))


if __name__ == '__main__':
    unittest.main()
