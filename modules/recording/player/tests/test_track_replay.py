"""`TrackReplay`: a producer's items out at their recorded latency after their capture, no sooner than the one before,
each item by its own tracks, a following gray picture track among them; a track without a recorded latency at its
capture; another camera's captures, what never came and what waits at a jump left out."""

import time
import unittest
from typing import Any, Callable

import numpy as np

from modules.recording import Capture, CaptureCallback, CaptureRole, LineSample, Picture, SourceFrame, TrackHeader, TrackReplay, \
    line_header, picture_header
from modules.video import Fidelity, PixelFormat

WAIT: float = 2.0       # s a test waits for what it expects


class Feed:
    """A player as the replay sees it: the tests hand the captures and the jumps."""
    def __init__(self) -> None:
        self.captures: list[CaptureCallback] = []
        self.jumps: list[Callable[[], None]] = []
        self.faults: dict[str, str] = {}

    def add_capture_callback(self, callback: CaptureCallback) -> None:
        self.captures.append(callback)

    def add_jump_callback(self, callback: Callable[[], None]) -> None:
        self.jumps.append(callback)

    def set_fault(self, name: str, reason: str) -> None:
        if reason:
            self.faults[name] = reason
        else:
            self.faults.pop(name, None)

    def hand(self, capture: Capture) -> None:
        for callback in self.captures:
            callback(capture)

    def jump(self) -> None:
        for callback in self.jumps:
            callback()


class MaskCodec:
    """A producer of a gray mask that follows the capture, and a line of the slots in it, both from one item, and a
    second item of its own, a count line."""
    def __init__(self) -> None:
        self._headers: list[TrackHeader] = [picture_header('mask', CaptureRole.FOLLOWS, PixelFormat.GRAY, Fidelity.LOSSY),
                                            line_header('slots', CaptureRole.FOLLOWS, ('slot',)),
                                            line_header('count', CaptureRole.FOLLOWS, ('count',))]

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [('mask', 'slots'), ('count',)]

    def samples(self, item: Any) -> list:
        return []

    def encode(self, sample: Any) -> dict[str, Any]:
        return {}

    def info(self, sample: Any) -> dict[str, dict[str, Any]]:
        return {}

    def decode(self, capture: Capture) -> list[Any]:
        if 'count' in capture.lines:
            return [('count', capture.timestamp, capture.lines['count'].rows[0]['count'])]
        mask: Picture | None = capture.pictures.get('mask')
        slots: LineSample | None = capture.lines.get('slots')
        return [('mask', capture.timestamp, int(mask.image[0, 0]) if mask is not None else None, [row['slot'] for row in slots.rows] if slots else None)]


def capture(timestamp: float, mask: tuple[int, float | None] | None = None, slots: tuple[list[int], float | None] | None = None,
            count: tuple[int, float | None] | None = None, cam_id: int = 0) -> Capture:
    """A capture at `timestamp` with what came of it: each (value, latency)."""
    pictures: dict[str, Picture] = {}
    latencies: dict[str, float | None] = {}
    lines: dict[str, LineSample] = {}
    if mask is not None:
        pictures['mask'] = Picture(np.full((4, 6), mask[0], np.uint8))
        latencies['mask'] = mask[1]
    if slots is not None:
        lines['slots'] = LineSample(timestamp, slots[1], [{'slot': slot} for slot in slots[0]])
    if count is not None:
        lines['count'] = LineSample(timestamp, count[1], [{'count': count[0]}])
    return Capture(cam_id, timestamp, SourceFrame(0, 0), pictures, latencies, lines, {})


class TrackReplayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.feed = Feed()
        self.replay = TrackReplay(self.feed, MaskCodec(), 0, 'Mask')
        self.out: list[tuple[float, Any]] = []
        self.replay.add_callback(lambda item: self.out.append((time.perf_counter(), item)))
        self.replay.start()
        self.addCleanup(self.replay.join, 2.0)
        self.addCleanup(self.replay.stop)

    def wait_for(self, count: int) -> None:
        deadline: float = time.perf_counter() + WAIT
        while len(self.out) < count and time.perf_counter() < deadline:
            time.sleep(0.005)
        self.assertEqual(len(self.out), count, self.out)

    def test_a_following_gray_picture_goes_out_its_recorded_latency_after_its_capture(self) -> None:
        now: float = time.perf_counter()
        self.feed.hand(capture(now, mask=(7, 0.15), slots=([1, 2], 0.15)))
        self.wait_for(1)
        sent, item = self.out[0]
        self.assertEqual(item, ('mask', now, 7, [1, 2]))
        self.assertGreaterEqual(sent, now + 0.15)
        self.assertLess(sent, now + 0.15 + 0.1)

    def test_each_item_by_its_own_latency_no_sooner_than_the_one_before(self) -> None:
        now: float = time.perf_counter()
        self.feed.hand(capture(now, mask=(1, 0.2), count=(3, 0.05)))
        self.feed.hand(capture(now + 0.01, count=(4, 0.02)))
        self.wait_for(3)
        self.assertEqual([item[0] for _, item in self.out], ['mask', 'count', 'count'])
        self.assertTrue(all(sent >= now + 0.2 for sent, _ in self.out))

    def test_a_track_without_a_recorded_latency_plays_at_its_capture(self) -> None:
        now: float = time.perf_counter() + 0.1
        self.feed.hand(capture(now, mask=(5, None), slots=([0], None)))
        self.wait_for(1)
        self.assertGreaterEqual(self.out[0][0], now)
        self.assertLess(self.out[0][0], now + 0.05)

    def test_a_picture_that_never_came_with_its_line_plays_the_line_alone(self) -> None:
        now: float = time.perf_counter()
        self.feed.hand(capture(now, slots=([2], 0.01)))
        self.wait_for(1)
        self.assertEqual(self.out[0][1], ('mask', now, None, [2]))

    def test_a_capture_without_the_producer_s_tracks_plays_nothing(self) -> None:
        self.feed.hand(capture(time.perf_counter()))
        time.sleep(0.05)
        self.assertEqual(self.out, [])

    def test_captures_without_its_items_set_its_fault_until_one_comes(self) -> None:
        now: float = time.perf_counter()
        with self.assertLogs('modules.recording.player.track_replay', 'WARNING') as logs:
            self.feed.hand(capture(now))
            self.feed.hand(capture(now + 0.01))
        self.assertEqual(list(self.feed.faults.values()), ['camera 0 mask: none'])
        self.assertEqual([r.getMessage() for r in logs.records], ['camera 0 mask: none'])
        self.feed.hand(capture(now + 0.02, count=(1, None)))
        self.feed.hand(capture(now + 0.03))
        self.assertEqual(self.feed.faults, {})

    def test_a_jump_clears_its_fault_and_judges_again(self) -> None:
        now: float = time.perf_counter()
        self.feed.hand(capture(now))
        self.feed.jump()
        self.assertEqual(self.feed.faults, {})
        self.feed.hand(capture(now + 0.01))
        self.assertEqual(list(self.feed.faults.values()), ['camera 0 mask: none'])

    def test_another_camera_s_captures_set_no_fault(self) -> None:
        self.feed.hand(capture(time.perf_counter(), cam_id=1))
        self.assertEqual(self.feed.faults, {})

    def test_another_camera_s_capture_is_not_played(self) -> None:
        self.feed.hand(capture(time.perf_counter(), count=(1, 0.0), cam_id=1))
        time.sleep(0.05)
        self.assertEqual(self.out, [])

    def test_a_jump_drops_what_waits(self) -> None:
        now: float = time.perf_counter()
        self.feed.hand(capture(now, count=(1, 0.2)))
        self.feed.jump()
        self.feed.hand(capture(now, count=(2, 0.01)))
        self.wait_for(1)
        time.sleep(0.25)
        self.assertEqual([item[2] for _, item in self.out], [2])


if __name__ == '__main__':
    unittest.main()
