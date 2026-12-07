"""PerceptionHealth: the producers' streams as one light, each camera's meter of each stream a part named after its
camera, its verdict read from the meter."""

import unittest

from modules.camera import StreamMeter, StreamSettings
from modules.perception import PerceptionHealth, PerceptionHealthSettings
from modules.utils import START_TIME, Verdict

RATE: float = 30.0


def meter(fps: float, name: str) -> StreamMeter:
    """A meter judged after `fps` items a second for two seconds."""
    settings = StreamSettings()
    settings.initialize()
    stream = StreamMeter(settings, name)
    for i in range(round(fps * 2.0) + 1):
        stream.add(i / fps, i / fps)
    stream.update(2.0, RATE)
    return stream


class TestPerceptionHealth(unittest.TestCase):
    def judged(self, streams: list[list[StreamMeter]]) -> PerceptionHealthSettings:
        settings = PerceptionHealthSettings()
        settings.initialize()
        health = PerceptionHealth(streams, settings)
        health.update(0.0)
        health.update(START_TIME)
        return settings

    def test_streams_at_their_rate_are_green(self) -> None:
        self.assertEqual(self.judged([[meter(RATE, 'poses')], [meter(RATE, 'perception_frames')]]).health, Verdict.GREEN)

    def test_it_is_the_worst_stream_s_and_names_its_camera(self) -> None:
        settings = self.judged([[meter(RATE, 'poses'), meter(RATE / 2, 'poses')], [meter(RATE, 'perception_frames')]])
        self.assertEqual(settings.health, Verdict.AMBER)
        self.assertEqual(settings.reason, 'camera 1: poses 15.0 fps of 30')

    def test_it_is_gray_at_the_start(self) -> None:
        settings = PerceptionHealthSettings()
        settings.initialize()
        PerceptionHealth([[meter(RATE / 2, 'poses')]], settings).update(0.0)
        self.assertEqual(settings.health, Verdict.GREY)


if __name__ == '__main__':
    unittest.main()
