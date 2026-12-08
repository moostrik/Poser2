"""`FrameHandOver`: a camera's picture tracks handed over together as one `Capture`, in order, each camera with its own
tracks, two chunks beside each other; a capture's line samples at its time, its pictures' recorded latencies, a picture
recorded as never come left out, and the info before a camera's first capture."""

import unittest

import numpy as np

from modules.recording import Capture, CaptureLine, CaptureRole, LineSample, LineTrack, Picture, TrackHeader, line_header
from modules.recording.player.frame_hand_over import FrameHandOver
from modules.recording.player.play_clock import PlayClock

COLOR, DEPTH, CONFIDENCE, READINGS = 'color', 'depth', 'confidence', 'readings'


def frames(times: list[float], latencies: dict[str, float | None] | None = None) -> list[CaptureLine]:
    """A camera's capture lines at `times`, with `latencies`; by default each picture's and the readings', which never
    came of frame 1."""
    def default(i: int) -> dict[str, float | None]:
        return {COLOR: 0.03, DEPTH: 0.05, CONFIDENCE: 0.05, **({READINGS: 0.02} if i != 1 else {})}
    return [CaptureLine(i, t, latencies if latencies is not None else default(i)) for i, t in enumerate(times)]


def readings(cam: list[CaptureLine]) -> str:
    """A camera's readings track as recorded: a row per capture, its frame number in `n`."""
    return 'frame,timestamp,n\n' + ''.join(f'{line.frame},{line.timestamp},{line.frame}\n' for line in cam)


class FakeReaders:
    """A chunk's readers as the hand-over sees them: its number, each camera's picture tracks, captures, line tracks,
    headers and clock."""
    def __init__(self, chunk: int = 0, times: dict[int, list[float]] | None = None, confidence: bool = False,
                 latencies: dict[str, float | None] | None = None) -> None:
        self.chunk = chunk
        self.tracks = {0: {COLOR, DEPTH} | ({CONFIDENCE} if confidence else set()), 1: {COLOR}}
        self.frames = {c: frames(t, latencies) for c, t in (times or {}).items()}
        self.clock = PlayClock(self.frames, {c: 0 for c in self.frames})
        header: TrackHeader = line_header(READINGS, CaptureRole.COMPLETES, ('n',))
        self.readings = {c: LineTrack(header, readings(cam)) for c, cam in self.frames.items()}

    def capture_line(self, cam_id: int, frame_id: int) -> CaptureLine | None:
        cam = self.frames.get(cam_id)
        return cam[frame_id] if cam is not None and 0 <= frame_id < len(cam) else None

    def lines(self, cam_id: int) -> dict[str, LineTrack]:
        return {READINGS: self.readings[cam_id]} if cam_id in self.readings else {}

    def held(self, cam_id: int) -> dict[str, TrackHeader]:
        return {}


class FrameHandOverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.hand_over = FrameHandOver()
        self.hand_over.start(FakeReaders(0, {0: [10.0, 10.02, 10.04, 10.06, 10.08, 10.10], 1: [10.0, 10.05, 10.1]}))
        self.captures: list[Capture] = []
        self.infos: list[int] = []
        self.hand_over.add_capture_callback(self.captures.append)
        self.hand_over.add_info_callback(lambda capture: self.infos.append(capture.cam_id))

    @property
    def out(self) -> list[tuple[int, int, int]]:
        """Each capture gone out: its camera, its chunk and its frame, from its color."""
        return [(c.cam_id, int(c.pictures[COLOR].image[1]), int(c.pictures[COLOR].image[0])) for c in self.captures]

    def push(self, frame_id: int, track: str, chunk: int = 0, cam: int = 0) -> None:
        self.hand_over.submit_frame(cam, track, Picture(np.array([frame_id, chunk])), chunk, frame_id)

    def test_a_capture_goes_out_with_all_its_pictures(self) -> None:
        self.push(4, COLOR)
        self.assertEqual(self.out, [])
        self.push(4, DEPTH)
        self.assertEqual(self.out, [(0, 0, 4)])
        self.assertEqual(sorted(self.captures[0].pictures), [COLOR, DEPTH])
        self.assertEqual(self.captures[0].source_frame.number, 4)

    def test_a_capture_carries_its_pictures_latencies_and_its_line_samples_at_its_time(self) -> None:
        self.push(4, COLOR)
        self.push(4, DEPTH)
        capture = self.captures[0]
        self.assertEqual(capture.latencies, {COLOR: 0.03, DEPTH: 0.05})
        self.assertEqual(capture.lines, {READINGS: LineSample(10.08, 0.02, [{'frame': '4', 'timestamp': '10.08', 'n': '4'}])})

    def test_a_line_sample_that_never_came_is_absent(self) -> None:
        self.push(1, COLOR)
        self.push(1, DEPTH)
        self.assertEqual(self.captures[0].lines, {})

    def test_a_picture_recorded_as_never_come_is_left_out(self) -> None:
        self.hand_over.start(FakeReaders(0, {0: [10.0, 10.02]}, latencies={COLOR: 0.03}))
        self.push(1, COLOR)
        self.push(1, DEPTH)
        self.assertEqual((list(self.captures[0].pictures), self.captures[0].latencies), ([COLOR], {COLOR: 0.03}))

    def test_a_picture_without_a_recorded_latency_comes_with_none(self) -> None:
        self.hand_over.start(FakeReaders(0, {0: [10.0, 10.02]}, latencies={COLOR: 0.03, DEPTH: None}))
        self.push(1, COLOR)
        self.push(1, DEPTH)
        self.assertEqual(self.captures[0].latencies, {COLOR: 0.03, DEPTH: None})

    def test_the_info_goes_once_per_camera_before_its_first_capture(self) -> None:
        self.push(1, COLOR)
        self.push(1, DEPTH)
        self.push(2, COLOR)
        self.push(2, DEPTH)
        self.push(0, COLOR, cam=1)
        self.assertEqual(self.infos, [0, 1])

    def test_a_capture_left_without_its_other_picture_is_dropped_and_counted(self) -> None:
        self.push(4, COLOR)
        self.push(5, COLOR)
        self.push(5, DEPTH)       # 4 never gets its depth
        self.push(4, DEPTH)       # too late: 5 went out
        self.assertEqual(self.out, [(0, 0, 5)])
        self.assertEqual(self.hand_over.take_dropped(), 1)
        self.assertEqual(self.hand_over.take_dropped(), 0)

    def test_a_capture_still_waiting_is_counted_at_a_following_start(self) -> None:
        self.push(5, COLOR)       # depth one picture short
        self.hand_over.start(FakeReaders(1, {0: [10.12]}), follows=True)
        self.assertEqual(self.hand_over.take_dropped(), 1)

    def test_a_capture_still_waiting_is_not_counted_at_a_jump(self) -> None:
        self.push(5, COLOR)       # depth one picture short
        self.hand_over.start(FakeReaders(0, {0: [10.0]}))
        self.assertEqual(self.hand_over.take_dropped(), 0)

    def test_a_capture_older_than_one_gone_out_is_dropped_and_counted(self) -> None:
        self.push(5, COLOR)
        self.push(5, DEPTH)
        self.push(4, COLOR)
        self.push(4, DEPTH)       # whole, but 5 went out
        self.assertEqual(self.out, [(0, 0, 5)])
        self.assertEqual(self.hand_over.take_dropped(), 1)

    def test_a_capture_goes_out_once_all_three_pictures_are_in(self) -> None:
        self.hand_over.start(FakeReaders(0, {0: [10.0, 10.02, 10.04]}, confidence=True))
        self.push(1, COLOR)
        self.push(1, DEPTH)
        self.assertEqual(self.out, [])
        self.push(1, CONFIDENCE)
        self.assertEqual(sorted(self.captures[0].pictures), [COLOR, CONFIDENCE, DEPTH])

    def test_another_chunk_s_pictures_are_not_handed_over(self) -> None:
        self.push(4, COLOR, chunk=1)
        self.push(4, DEPTH, chunk=1)
        self.assertEqual(self.out, [])

    def test_a_camera_with_one_picture_track_goes_out_with_it(self) -> None:
        self.push(1, COLOR, cam=1)
        self.assertEqual(self.out, [(1, 0, 1)])

    def test_the_next_chunk_plays_beside_the_one_ending_each_camera_in_order(self) -> None:
        self.hand_over.follow(FakeReaders(1, {0: [10.12], 1: [10.15]}))
        self.push(0, COLOR, chunk=1, cam=1)       # camera 1's chunk ended first: its next goes out
        self.push(5, COLOR, chunk=0)              # camera 0 still plays the first
        self.push(5, DEPTH, chunk=0)
        self.push(2, COLOR, chunk=0, cam=1)       # older than camera 1's capture gone out: dropped
        self.assertEqual(self.out, [(1, 1, 0), (0, 0, 5)])

    def test_a_retired_chunk_s_pictures_are_not_handed_over(self) -> None:
        readers = FakeReaders(1, {0: [10.12]})
        self.hand_over.follow(readers)
        self.hand_over.retire(readers)
        self.push(0, COLOR, chunk=1, cam=1)
        self.assertEqual(self.out, [])

    def test_drift_is_the_recorded_time_between_the_cameras_in_ms(self) -> None:
        self.push(2, COLOR)
        self.push(2, DEPTH)       # camera 0 at 10.04
        self.push(1, COLOR, cam=1)    # camera 1 at 10.05
        self.assertAlmostEqual(self.hand_over.drift, 10.0)

    def test_stopped_nothing_is_handed_over(self) -> None:
        self.hand_over.start(None)
        self.push(4, COLOR)
        self.push(4, DEPTH)
        self.assertEqual(self.out, [])


if __name__ == '__main__':
    unittest.main()
