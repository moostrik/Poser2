"""The rig's camera health: the worst camera's verdict as its one light, gray at the start, and the log line as a
camera turns worse. It asks stand-in cameras their status, so the interesting cases (one camera out of four off) need
no hardware."""

import unittest
from dataclasses import replace

from modules.camera import CameraHealth, CameraHealthSettings, CameraStatus
from modules.utils import Verdict


class _Source:
    """A camera that says `status` of itself."""

    def __init__(self, health: Verdict = Verdict.GREEN, reason: str = '') -> None:
        self.current: CameraStatus = CameraStatus(health, reason=reason)

    def status(self) -> CameraStatus:
        return self.current


def _named(sources: list[_Source]) -> list[_Source]:
    """The stand-ins named as the backends name their cameras, by cam_id."""
    for cam_id, source in enumerate(sources):
        source.current = replace(source.current, name=f'camera {cam_id}')
    return sources


def _judged(sources: list[_Source]) -> CameraHealthSettings:
    """The light after the start."""
    settings = CameraHealthSettings()
    health = CameraHealth(sources, settings)
    health.update(0.0)
    health.update(10.0)
    return settings


class TestCameraHealth(unittest.TestCase):
    def test_it_is_gray_for_10_s(self) -> None:
        settings = CameraHealthSettings()
        health = CameraHealth([_Source(Verdict.RED, 'not running')], settings)
        with self.assertNoLogs('modules.utils.health_light', 'WARNING'):
            health.update(100.0)
            health.update(109.9)
        self.assertEqual(settings.health, Verdict.GREY)
        with self.assertLogs('modules.utils.health_light', 'WARNING'):
            health.update(110.0)
        self.assertEqual(settings.health, Verdict.RED)

    def test_all_green_is_green(self) -> None:
        with self.assertNoLogs('modules.utils.health_light', 'WARNING'):
            self.assertEqual(_judged([_Source(), _Source()]).health, Verdict.GREEN)

    def test_it_is_the_worst_camera_s(self) -> None:
        sources = [_Source(), _Source(Verdict.AMBER, 'video 20.0 fps of 30'), _Source(), _Source()]
        self.assertEqual(_judged(sources).health, Verdict.AMBER)

    def test_its_light_names_each_camera_off_with_its_reason(self) -> None:
        sources = _named([_Source(), _Source(Verdict.AMBER, 'video 20.0 fps of 30'), _Source(), _Source(Verdict.RED, 'not running')])
        settings = _judged(sources)
        self.assertEqual(settings.reason, 'camera 1: video 20.0 fps of 30; camera 3: not running')
        sources[1].current = CameraStatus(Verdict.GREEN, reason='', name='camera 1')
        sources[3].current = CameraStatus(Verdict.GREEN, reason='', name='camera 3')
        health = CameraHealth(sources, settings)
        health.update(0.0)
        health.update(10.0)
        self.assertEqual(settings.reason, '')

    def test_no_cameras_is_green(self) -> None:
        self.assertEqual(_judged([]).health, Verdict.GREEN)

    def test_as_a_camera_turns_worse_the_log_says_why_once(self) -> None:
        sources, settings = [_Source(), _Source()], CameraHealthSettings()
        health = CameraHealth(sources, settings)
        health.update(0.0)
        health.update(10.0)
        sources[1].current = CameraStatus(Verdict.AMBER, reason='video 20.0 fps of 30', name='camera 1')
        with self.assertLogs('modules.utils.health_light', 'WARNING') as logs:
            health.update(11.0)
            health.update(12.0)
        sources[1].current = CameraStatus(Verdict.RED, reason='not running', name='camera 1')
        with self.assertLogs('modules.utils.health_light', 'WARNING') as red:
            health.update(13.0)
            health.update(14.0)
        self.assertEqual([line.getMessage() for line in logs.records], ['Camera health: camera 1: video 20.0 fps of 30'])
        self.assertEqual([line.getMessage() for line in red.records], ['Camera health: camera 1: not running'])
        self.assertEqual(settings.health, Verdict.RED)


if __name__ == '__main__':
    unittest.main()
