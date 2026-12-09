"""The camera's track codecs: a camera's frames, its tracklets and a pipeline's masks through their encode and back
through their decode, as a recording keeps them (the lines as CSV, the headers as JSON), the depth's codes and the
masks' levels."""

import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from modules.camera import (COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, MASK_SLOTS_TRACK, MASKS_TRACK, NO_SLOT, PLAYERS_TRACK,
                            CAMERA_TRACK, TRACKLETS_TRACK, CameraFrame, CameraMasks, CameraTrackCodec,
                            CameraTracklet, CameraTracklets, CameraTrackInfo, DepthAlignment, FrameType, ImuReading,
                            MasksTrackCodec, SensorReading,
                            TrackingStatus, TrackletTrackCodec, Tracklet, codes_depth, depth_codes, line_imu, line_sensor)
from modules.camera.track_codec import level_slots, slot_levels
from modules.recording import Capture, CaptureRole, ChunkFiles, ChunkWriter, LineSample, Picture, Row, SourceFrame, TrackHeader, \
    TrackKind, read_captures, read_line_track
from modules.utils import Rect

LENS: list[list[float]] = [[538.0, 0.0, 450.0], [0.0, 538.0, 360.0], [0.0, 0.0, 1.0]]


def played(codec: Any, items: list[Any], timestamp: float, played_at: float) -> Capture:
    """The items through the codec, their rows and headers written to a chunk's files and read back, played as one
    capture at `played_at` on the play's clock."""
    pictures: dict[str, Picture] = {}
    rows: dict[str, list[Row]] = {}
    latencies: dict[str, float | None] = {}
    infos: dict[str, dict[str, Any]] = {}
    for item in items:
        for sample in codec.samples(item):
            infos |= codec.info(sample)
            latency: float | None = sample.arrival - sample.timestamp if sample.arrival is not None else None
            for name, value in codec.encode(sample).items():
                latencies[name] = latency
                if isinstance(value, Picture):
                    pictures[name] = value
                else:
                    rows[name] = value
    with tempfile.TemporaryDirectory() as folder:
        files = ChunkFiles(Path(folder), 0, 0)
        writer = ChunkWriter(files, 60.0, codec.headers)
        writer.write(timestamp, rows, latencies, infos)
        writer.close()
        captures = read_captures(files)
        assert captures.info is not None
        headers: dict[str, TrackHeader] = {h.name: h for h in captures.info.headers}
        [line] = captures.lines
        lines: dict[str, LineSample] = {}
        for header in captures.info.lines:
            track = read_line_track(files, header)
            sample: LineSample | None = track.sample(line) if track is not None else None
            if sample is not None:
                lines[header.name] = sample
    return Capture(0, played_at, SourceFrame(0, 7), pictures, {name: line.latencies[name] for name in pictures}, lines, headers)


def color(timestamp: float, straightened: bool = False) -> CameraFrame:
    return CameraFrame(0, FrameType.VIDEO, np.full((72, 96, 3), 90, np.uint8), timestamp,
                       imu=ImuReading(-30.5, 1.25), sensor=SensorReading(1000, 100), intrinsics=LENS,
                       arrival=timestamp + 0.02, mirror=not straightened, straightened=straightened)


def depth(timestamp: float, confidence: bool = True) -> CameraFrame:
    alignment = DepthAlignment(LENS, LENS, (96, 72), [[1.0, 0.0, 0.0, -0.075], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    return CameraFrame(0, FrameType.DEPTH, np.full((30, 40), 1503, np.uint16), timestamp, arrival=timestamp + 0.03,
                       confidence=np.full((30, 40), 200, np.uint8) if confidence else None, alignment=alignment,
                       straightened=False)


class DepthCodesTest(unittest.TestCase):
    def test_millimeters_become_codes_of_the_step_and_back(self) -> None:
        mm = np.array([[0, 99, 100, 1503, 20000]], np.uint16)
        codes = depth_codes(mm)
        self.assertEqual(codes.tolist(), [[0, 33, 33, 501, 4095]])
        self.assertEqual(codes_depth(codes).tolist(), [[0, 0, 0, 1503, 12285]])

    def test_what_the_codec_leaves_near_zero_is_no_depth(self) -> None:
        self.assertEqual(codes_depth(np.array([[1, 4, 33, 34]], np.uint16)).tolist(), [[0, 0, 0, 102]])


class CameraTrackCodecTest(unittest.TestCase):
    def test_the_headers_with_and_without_depth(self) -> None:
        self.assertEqual([h.name for h in CameraTrackCodec(False).headers], [COLOR_TRACK, CAMERA_TRACK])
        names = [(h.name, h.kind) for h in CameraTrackCodec(True).headers]
        self.assertEqual(names, [(COLOR_TRACK, TrackKind.PICTURE), (CAMERA_TRACK, TrackKind.LINE),
                                 (DEPTH_TRACK, TrackKind.PICTURE), (CONFIDENCE_TRACK, TrackKind.PICTURE)])

    def test_a_color_frame_comes_back_stamped_with_the_capture(self) -> None:
        capture = played(CameraTrackCodec(False), [color(2.0)], 2.0, 50.0)
        [frame] = CameraTrackCodec(False).decode(capture)
        self.assertEqual((frame.kind, frame.timestamp, frame.mirror, frame.straightened, frame.nv12), (FrameType.VIDEO, 50.0, True, False, False))
        self.assertEqual(frame.intrinsics, LENS)
        self.assertEqual((frame.imu, frame.sensor), (ImuReading(-30.5, 1.25), SensorReading(1000, 100)))
        self.assertAlmostEqual(capture.lines[CAMERA_TRACK].latency or 0.0, 0.02)
        np.testing.assert_array_equal(frame.image, np.full((72, 96, 3), 90, np.uint8))

    def test_missing_readings_come_back_missing(self) -> None:
        frame = color(2.0)
        frame = CameraFrame(0, FrameType.VIDEO, frame.image, 2.0, intrinsics=LENS, straightened=False)
        [back] = CameraTrackCodec(False).decode(played(CameraTrackCodec(False), [frame], 2.0, 3.0))
        self.assertEqual((back.imu, back.sensor), (None, None))

    def test_a_column_the_file_was_written_without_reads_as_an_empty_cell(self) -> None:
        older = LineSample(1.0, None, [{'tilt': '-30.5', 'roll': '1.25'}])
        self.assertEqual((line_imu(older), line_sensor(older)), (ImuReading(-30.5, 1.25), None))

    def test_an_imu_reading_without_a_sensor_reading_comes_back_alone(self) -> None:
        frame = CameraFrame(0, FrameType.VIDEO, color(2.0).image, 2.0, imu=ImuReading(-30.5, 1.25), intrinsics=LENS, straightened=False)
        [back] = CameraTrackCodec(False).decode(played(CameraTrackCodec(False), [frame], 2.0, 3.0))
        self.assertEqual((back.imu, back.sensor), (ImuReading(-30.5, 1.25), None))

    def test_a_depth_frame_comes_back_in_millimeters_of_the_step_with_its_confidence_and_alignment(self) -> None:
        codec = CameraTrackCodec(True)
        capture = played(codec, [color(2.0, straightened=True), depth(2.0)], 2.0, 9.0)
        video, back = codec.decode(capture)
        self.assertTrue(video.straightened)
        self.assertEqual((back.kind, back.timestamp, back.straightened), (FrameType.DEPTH, 9.0, False))
        self.assertEqual(int(back.image[0, 0]), 1503)
        assert back.confidence is not None and back.alignment is not None
        self.assertEqual(int(back.confidence[0, 0]), 200)
        self.assertEqual(back.alignment, depth(2.0).alignment)

    def test_a_depth_frame_without_its_confidence_fails_its_encode(self) -> None:
        codec = CameraTrackCodec(True)
        [sample] = codec.samples(depth(2.0, confidence=False))
        with self.assertRaises(ValueError):
            codec.encode(sample)

    def test_without_depth_a_depth_frame_goes_nowhere(self) -> None:
        self.assertEqual(CameraTrackCodec(False).samples(depth(2.0)), [])

    def test_the_info_of_a_capture(self) -> None:
        info = CameraTrackInfo.of(played(CameraTrackCodec(True), [color(2.0), depth(2.0)], 2.0, 3.0).headers)
        self.assertEqual((info.straightened, info.size, info.mirror, info.depth, info.step_mm), (False, (96, 72), True, True, 3))
        self.assertEqual(info.alignment, depth(2.0).alignment)

    def test_a_clip_of_before_keeps_no_info_and_plays_straight(self) -> None:
        info = CameraTrackInfo.of({})
        self.assertEqual((info.straightened, info.size, info.intrinsics, info.mirror, info.depth), (None, None, None, False, False))
        capture = Capture(0, 1.0, SourceFrame(0, 0), {COLOR_TRACK: Picture(np.zeros((72, 96, 3), np.uint8))}, {}, {}, {})
        [frame] = CameraTrackCodec(False).decode(capture)
        self.assertTrue(frame.straightened)

    def test_a_clip_of_before_decoded_to_gray_plays_gray(self) -> None:
        capture = Capture(0, 1.0, SourceFrame(0, 0), {COLOR_TRACK: Picture(np.zeros((72, 96), np.uint8))}, {}, {}, {})
        [frame] = CameraTrackCodec(False).decode(capture)
        self.assertEqual((frame.image.shape, frame.nv12), ((72, 96), False))

    def test_a_clip_of_before_decoded_to_nv12_plays_nv12(self) -> None:
        capture = Capture(0, 1.0, SourceFrame(0, 0), {COLOR_TRACK: Picture(np.zeros((108, 96), np.uint8), True)}, {}, {}, {})
        [frame] = CameraTrackCodec(False).decode(capture)
        self.assertEqual((frame.image.shape, frame.nv12), ((108, 96), True))


def tracklets(timestamp: float, players: bool, straightened: bool = True) -> CameraTracklets:
    tracklet = CameraTracklet(cam_id=0, id=4, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=6,
                              timestamp=timestamp, track_id=1)
    held = {0: Tracklet(0, 1, timestamp=timestamp, created_at=timestamp - 5.0, last_active=timestamp - 0.1,
                        status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), device_id=4, device_age=6)}
    return CameraTracklets(0, timestamp, [tracklet], arrival=timestamp + 0.033, straightened=straightened,
                           players=held if players else None)


class TrackletTrackCodecTest(unittest.TestCase):
    def test_the_tracklets_come_back_stamped_with_the_capture(self) -> None:
        codec = TrackletTrackCodec(False)
        self.assertEqual([h.name for h in codec.headers], [TRACKLETS_TRACK])
        capture = played(codec, [tracklets(2.0, players=True)], 2.0, 50.0)
        [back] = codec.decode(capture)
        [tracklet] = back.tracklets
        self.assertEqual((back.timestamp, back.straightened, back.players), (50.0, True, None))
        self.assertEqual((tracklet.id, tracklet.status, tracklet.roi, tracklet.age, tracklet.timestamp, tracklet.track_id),
                         (4, TrackingStatus.TRACKED, Rect(0.1, 0.2, 0.3, 0.4), 6, 50.0, 1))
        self.assertAlmostEqual(capture.lines[TRACKLETS_TRACK].latency or 0.0, 0.033)

    def test_the_players_times_move_onto_the_play_s_clock(self) -> None:
        codec = TrackletTrackCodec(True)
        self.assertEqual([h.name for h in codec.headers], [TRACKLETS_TRACK, PLAYERS_TRACK])
        [back] = codec.decode(played(codec, [tracklets(2.0, players=True)], 2.0, 50.0))
        assert back.players is not None
        player = back.players[0]
        self.assertEqual((player.track_id, player.device_id, player.device_age, player.status), (1, 4, 6, TrackingStatus.TRACKED))
        self.assertAlmostEqual(player.timestamp, 50.0)
        self.assertAlmostEqual(player.created_at, 45.0)
        self.assertAlmostEqual(player.last_active, 49.9)

    def test_a_camera_that_held_no_players_plays_none(self) -> None:
        codec = TrackletTrackCodec(True)
        [back] = codec.decode(played(codec, [tracklets(2.0, players=False)], 2.0, 3.0))
        self.assertIsNone(back.players)

    def test_a_tracklet_without_the_track_id_column_is_on_no_slot(self) -> None:
        row: Row = {'id': '5', 'status': 'TRACKED', 'box_x': '0.1', 'box_y': '0.2', 'box_width': '0.3', 'box_height': '0.4', 'age': '3'}
        capture = Capture(0, 1.0, SourceFrame(0, 0), {}, {}, {TRACKLETS_TRACK: LineSample(1.0, None, [row])}, {})
        [back] = TrackletTrackCodec(False).decode(capture)
        self.assertEqual([(t.id, t.track_id) for t in back.tracklets], [(5, None)])

    def test_a_capture_without_tracklets_plays_none(self) -> None:
        self.assertEqual(TrackletTrackCodec(True).decode(Capture(0, 1.0, SourceFrame(0, 0), {}, {}, {}, {})), [])

    def test_tracklets_not_straightened_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            TrackletTrackCodec(False).samples(tracklets(2.0, players=False, straightened=False))


def slot_mask(slots: int) -> np.ndarray:
    """A mask of `slots` players side by side, each a band, the rest none."""
    mask: np.ndarray = np.full((48, 64), NO_SLOT, np.uint8)
    for slot in range(slots):
        mask[8:40, slot * 8:slot * 8 + 6] = slot
    return mask


def masks(timestamp: float, slots: int, image: bool = True, straightened: bool = True) -> CameraMasks:
    return CameraMasks(0, timestamp, slot_mask(slots) if image else None, frozenset(range(slots)), straightened=straightened)


class MasksTrackCodecTest(unittest.TestCase):
    def test_the_headers_follow_the_capture(self) -> None:
        headers = MasksTrackCodec(3).headers
        self.assertEqual([(h.name, h.kind, h.role) for h in headers],
                         [(MASKS_TRACK, TrackKind.PICTURE, CaptureRole.FOLLOWS), (MASK_SLOTS_TRACK, TrackKind.LINE, CaptureRole.FOLLOWS)])

    def test_every_slot_comes_back_from_coding_that_moves_each_level_by_less_than_half_the_gap(self) -> None:
        for count in (1, 3, 8):
            levels = slot_levels(slot_mask(count), count)
            half_gap: int = int(255 / count / 2) - 1
            noise = np.random.default_rng(count).integers(-half_gap, half_gap + 1, levels.shape)
            coded = np.clip(levels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            self.assertTrue(np.array_equal(level_slots(coded, count), slot_mask(count)), count)

    def test_a_mask_comes_back_stamped_with_the_capture_with_its_slots(self) -> None:
        codec = MasksTrackCodec(3)
        [back] = codec.decode(played(codec, [masks(2.0, 3)], 2.0, 3.0))
        self.assertEqual((back.timestamp, back.slots, back.straightened), (3.0, frozenset({0, 1, 2}), True))
        self.assertTrue(np.array_equal(back.image, slot_mask(3)))

    def test_the_levels_are_read_by_the_count_recorded(self) -> None:
        capture = played(MasksTrackCodec(2), [masks(2.0, 2)], 2.0, 3.0)
        [back] = MasksTrackCodec(5).decode(capture)
        self.assertTrue(np.array_equal(back.image, slot_mask(2)))

    def test_a_frame_without_a_mask_fills_no_picture_and_plays_none(self) -> None:
        codec = MasksTrackCodec(2)
        [sample] = codec.samples(masks(2.0, 0, image=False))
        self.assertNotIn(MASKS_TRACK, codec.encode(sample))
        capture = played(codec, [masks(2.0, 0, image=False)], 2.0, 3.0)      # its fill recorded as never come: left out
        [back] = codec.decode(capture)
        self.assertIsNone(back.image)
        self.assertEqual(back.slots, frozenset())

    def test_a_capture_without_masks_plays_none(self) -> None:
        self.assertEqual(MasksTrackCodec(1).decode(Capture(0, 1.0, SourceFrame(0, 0), {}, {}, {}, {})), [])

    def test_masks_not_straightened_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            MasksTrackCodec(1).samples(masks(2.0, 1, straightened=False))


if __name__ == '__main__':
    unittest.main()
