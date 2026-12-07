"""The camera's player selection runs in the crop Script from its source: what the Script relies on."""

import inspect
import unittest

from modules.camera.oak4.stages.player_selection import expired_slots, first_stamps, select_players, player_slots
from modules.camera.oak4.stages.pose_crop import CameraPoseCropSettings


class PlayerSelectionTest(unittest.TestCase):
    def test_its_source_runs_on_its_own(self) -> None:
        scope: dict = {}
        for function in (player_slots, first_stamps, select_players, expired_slots):
            exec(inspect.getsource(function), scope)
        settings = CameraPoseCropSettings()
        enter, stay = settings.enter, settings.stay
        gates = (enter.delay, enter.center, enter.height, enter.bottom, stay.center, stay.height)
        slots = scope['player_slots'](1, 2)
        track = (7, 10, True, False, 0.4, 0.25, 0.2, 0.7)
        stamps = scope['first_stamps']({7: 0.5, 9: 0.5}, [track, (9, 0, False, True, 0.0, 0.0, 0.0, 0.0)], 1.0)
        self.assertEqual(stamps, {7: 0.5})      # 9 is removed
        slots, found = scope['select_players'](slots, [track], stamps, gates, 1.0)
        self.assertEqual((slots, found), ({2: (7, 1.0), 3: None}, {2: track}))
        self.assertEqual(scope['expired_slots'](slots, 3.5, 2.0), [2])


if __name__ == '__main__':
    unittest.main()
