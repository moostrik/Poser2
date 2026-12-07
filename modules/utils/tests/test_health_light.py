"""HealthLight: the worst part's verdict, gray counted as green and gray at the start, one log line as a part turns
worse, and the reasons of the parts that are off."""

import unittest
from dataclasses import dataclass

from modules.utils import START_TIME, HealthLight, Verdict


@dataclass
class _Part:
    name: str
    health: Verdict = Verdict.GREEN
    reason: str = ''


def _started(parts: list[_Part]) -> HealthLight:
    """A light past its start."""
    light = HealthLight('Test')
    light.update(0.0, parts)
    light.update(START_TIME, parts)
    return light


class TestHealthLight(unittest.TestCase):
    def test_it_is_gray_for_the_start(self) -> None:
        parts = [_Part('a', Verdict.RED, 'down')]
        light = HealthLight('Test')
        with self.assertNoLogs('modules.utils.health_light', 'WARNING'):
            light.update(100.0, parts)
            light.update(100.0 + START_TIME - 0.1, parts)
        self.assertEqual((light.health, light.reason), (Verdict.GREY, ''))
        with self.assertLogs('modules.utils.health_light', 'WARNING'):
            light.update(100.0 + START_TIME, parts)
        self.assertEqual(light.health, Verdict.RED)

    def test_it_is_the_worst_part_s_gray_counted_as_green(self) -> None:
        self.assertEqual(_started([_Part('a'), _Part('b', Verdict.AMBER, 'slow'), _Part('c')]).health, Verdict.AMBER)
        self.assertEqual(_started([_Part('a', Verdict.GREY), _Part('b')]).health, Verdict.GREEN)
        self.assertEqual(_started([]).health, Verdict.GREEN)

    def test_its_reason_names_each_part_off(self) -> None:
        light = _started([_Part('a', Verdict.AMBER, 'slow'), _Part('b'), _Part('c', Verdict.RED, 'down')])
        self.assertEqual(light.reason, 'a: slow; c: down')

    def test_as_a_part_turns_worse_the_log_says_why_once(self) -> None:
        parts = [_Part('a'), _Part('b')]
        light = _started(parts)
        parts[1].health, parts[1].reason = Verdict.AMBER, 'slow'
        with self.assertLogs('modules.utils.health_light', 'WARNING') as amber:
            light.update(11.0, parts)
            light.update(12.0, parts)
        parts[1].health, parts[1].reason = Verdict.RED, 'down'
        with self.assertLogs('modules.utils.health_light', 'WARNING') as red:
            light.update(13.0, parts)
            light.update(14.0, parts)
        self.assertEqual([line.getMessage() for line in amber.records], ['Test health: b: slow'])
        self.assertEqual([line.getMessage() for line in red.records], ['Test health: b: down'])
        self.assertEqual(light.health, Verdict.RED)


if __name__ == '__main__':
    unittest.main()
