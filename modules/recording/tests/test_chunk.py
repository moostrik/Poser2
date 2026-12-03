"""A chunk's metadata: its lines written and read back; its parts merged, and finished after a crash; a recording's
folder name."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules import video
from modules.camera import CameraTracklet, DepthAlignment, FrameReadings, SourceFrame, Tracklet, TrackingStatus
from modules.recording.chunk import IMAGE_TRACKS, VERSION, ChunkInfo, Track, FrameMetadata, chunk_tracks, RefusedError, VersionError, finish_unmerged, frame_line, info_line, \
    info_values, make_chunk_name, make_file_name, make_folder_name, make_metadata_name, merge_chunk, parse_metadata, read_metadata, tags_info
from modules.recording.player.chunk_readers import ChunkReaders, Decoding
from modules.recording.player.recording_folder import RecordingFolder
from modules.video import StreamWriter
from modules.recording.tests.recordings import LENS
from modules.utils import Rect


class MetadataTest(unittest.TestCase):
    def test_the_lines_read_back(self) -> None:
        info = ChunkInfo(900, 720, LENS, True, 60.0)
        points = np.array([[0.1, 0.2, 0.9]] * 17, dtype=np.float32)
        tracklet = CameraTracklet(cam_id=2, id=4, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=7, timestamp=1.5)
        box = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        text = (info_line(info) + frame_line(0, FrameMetadata(1.5, FrameReadings(-30.0, 1.0, 1000, 100), 0.01, [tracklet], 0.033,
                                                              {3: (box, points)}, 0.05))
                + frame_line(1, FrameMetadata(1.6, FrameReadings(math.nan, 1.0, 1000, 100), None, None, None))
                + frame_line(2, FrameMetadata(1.7, None, 0.01, [], 0.03)))
        metadata = parse_metadata(text, cam_id=2)
        self.assertEqual(metadata.info, info)
        first = metadata.frames[0]
        self.assertEqual((first.timestamp, first.readings, first.video_latency, first.tracklet_latency),
                         (1.5, FrameReadings(-30.0, 1.0, 1000, 100), 0.01, 0.033))
        assert first.tracklets is not None
        self.assertEqual((first.tracklets[0].cam_id, first.tracklets[0].id, first.tracklets[0].status, first.tracklets[0].roi, first.tracklets[0].age),
                         (2, 4, TrackingStatus.TRACKED, Rect(0.1, 0.2, 0.3, 0.4), 7))
        assert first.poses is not None
        np.testing.assert_array_almost_equal(first.poses[3][0], box)
        np.testing.assert_array_almost_equal(first.poses[3][1], points)
        self.assertEqual(first.pose_latency, 0.05)
        self.assertIsNone(metadata.frames[1].poses)
        assert metadata.frames[1].readings is not None
        self.assertTrue(math.isnan(metadata.frames[1].readings.tilt))
        self.assertIsNone(metadata.frames[1].tracklets)
        self.assertIsNone(metadata.frames[2].readings)
        self.assertEqual(metadata.frames[2].tracklets, [])

    def test_a_tracklet_is_written_without_points_and_an_old_one_s_are_skipped_without_a_warning(self) -> None:
        info = info_line(ChunkInfo(900, 720, LENS, True, 60.0))
        tracklet = CameraTracklet(cam_id=0, id=4, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=7, timestamp=1.5)
        values = json.loads(frame_line(0, FrameMetadata(1.5, tracklets=[tracklet])))
        self.assertNotIn('keypoints', values['tracklets'][0])
        values['tracklets'][0]['keypoints'] = [[0.1, 0.2, 0.9]] * 17
        with self.assertNoLogs('modules.recording.chunk', 'WARNING'):
            self.assertEqual(parse_metadata(info + json.dumps(values)).frames[0].tracklets, [tracklet])

    def test_the_source_frame_reads_back(self) -> None:
        text = info_line(ChunkInfo(900, 720, LENS, True, 60.0)) + frame_line(0, FrameMetadata(1.5, source_frame=SourceFrame(1, 42))) \
            + frame_line(1, FrameMetadata(1.6))
        self.assertEqual([frame.source_frame for frame in parse_metadata(text).frames], [SourceFrame(1, 42), None])

    def test_the_players_read_back_and_their_track_is_held(self) -> None:
        players = {1: Tracklet(0, 1, timestamp=1.5, created_at=1.25, last_active=1.5, status=TrackingStatus.TRACKED,
                               roi=Rect(0.25, 0.1875, 0.5, 0.125), device_id=7, device_age=12)}
        text = info_line(ChunkInfo(900, 720, LENS, True, 60.0, players=True)) + frame_line(0, FrameMetadata(1.5, players=players)) \
            + frame_line(1, FrameMetadata(1.6, players={})) + frame_line(2, FrameMetadata(1.7))
        metadata = parse_metadata(text)
        self.assertEqual([frame.players for frame in metadata.frames], [players, {}, None])
        self.assertIn(Track.PLAYERS, chunk_tracks(metadata.info))

    def test_a_tracklet_reads_back_with_its_slot(self) -> None:
        tracklet = CameraTracklet(0, 4, TrackingStatus.TRACKED, Rect(0.25, 0.1875, 0.5, 0.125), 9, 1.5, track_id=2)
        text = info_line(ChunkInfo(900, 720, LENS, True, 60.0, tracklets=True)) + frame_line(0, FrameMetadata(1.5, tracklets=[tracklet]))
        self.assertEqual(parse_metadata(text).frames[0].tracklets, [tracklet])

    def test_the_depth_alignment_reads_back(self) -> None:
        alignment = DepthAlignment([[212.4, 0.0, 240.6], [0.0, 212.4, 149.4], [0.0, 0.0, 1.0]], LENS, (896, 720),
                                   [[1.0, 0.0, 0.0, -0.0376], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        info = ChunkInfo(896, 720, LENS, True, 60.0, alignment)
        self.assertEqual(parse_metadata(info_line(info)).info, info)

    def test_a_line_cut_off_by_a_crash_ends_the_list(self) -> None:
        text = info_line(ChunkInfo(900, 720, LENS, True, 60.0)) + frame_line(0, FrameMetadata(1.5)) + '{"frame": 1, "ti'
        self.assertEqual(len(parse_metadata(text).frames), 1)


class MissingNumberTest(unittest.TestCase):
    INFO: str = info_line(ChunkInfo(900, 720, LENS, True, 60.0))

    def frame(self) -> FrameMetadata:
        """A frame with a number missing in each of its tracks."""
        tracklet = CameraTracklet(cam_id=0, id=4, status=TrackingStatus.TRACKED, roi=Rect(0.1, float('nan'), 0.3, 0.4), age=7,
                                  timestamp=1.5)
        points = np.column_stack((np.full((17, 2), np.nan), np.zeros(17))).astype(np.float32)
        return FrameMetadata(1.5, FrameReadings(float('nan'), float('nan'), 1000, 100), 0.01, [tracklet], 0.033,
                             {3: (np.full(4, np.nan, np.float32), points)}, 0.05)

    def check(self, line: str) -> None:
        read = parse_metadata(self.INFO + line).frames[0]
        assert read.readings is not None and read.tracklets is not None and read.poses is not None
        self.assertTrue(np.isnan(read.readings.tilt) and np.isnan(read.readings.roll))
        self.assertEqual((read.readings.exposure, read.readings.iso), (1000, 100))
        self.assertTrue(np.isnan(read.tracklets[0].roi.y))
        box, points = read.poses[3]
        self.assertTrue(np.isnan(box).all() and np.isnan(points[:, :2]).all() and not points[:, 2].any())

    def test_a_missing_number_is_written_as_null_and_read_as_nan(self) -> None:
        line: str = frame_line(0, self.frame())
        self.assertNotIn('NaN', line)
        values = json.loads(line)
        self.assertEqual((values['readings']['tilt'], values['tracklets'][0]['roi'][1],
                          values['poses']['3']['box'][0], values['poses']['3']['points'][0]), (None, None, None, [None, None, 0.0]))
        self.check(line)

    def test_the_nan_of_a_chunk_written_before_is_read(self) -> None:
        self.check(frame_line(0, self.frame()).replace(', "track_id": null', '').replace(', "source_frame": null, "players": null', '').replace('null', 'NaN'))

    def test_the_writer_refuses_a_nan(self) -> None:
        with self.assertRaises(ValueError):
            frame_line(0, FrameMetadata(1.5, video_latency=float('nan')))

    def test_an_empty_poses_entry_is_told_apart_from_none(self) -> None:
        frames = parse_metadata(self.INFO + frame_line(0, FrameMetadata(1.5, poses={})) + frame_line(1, FrameMetadata(1.6))).frames
        self.assertEqual((frames[0].poses, frames[1].poses), ({}, None))


class StraightMirrorTest(unittest.TestCase):
    def test_a_chunk_that_says_straight_and_holds_a_mirror_is_refused_by_its_line_and_its_tags(self) -> None:
        both = ChunkInfo(320, 240, LENS, True, 60.0, straightened=True)
        with self.assertRaisesRegex(RefusedError, 'straight and holds a mirror'):
            parse_metadata(info_line(both) + frame_line(0, FrameMetadata(1.5)))
        with self.assertRaisesRegex(RefusedError, 'straight and holds a mirror'):
            tags_info({key: json.dumps(value) if value is None or isinstance(value, (list, dict)) else str(value)
                       for key, value in info_values(both).items()})


class UnknownFieldTest(unittest.TestCase):
    def test_lines_with_fields_the_reader_does_not_know_read_back_whole(self) -> None:
        alignment = DepthAlignment(LENS, LENS, (896, 720), [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        info = ChunkInfo(896, 720, LENS, True, 60.0, alignment, tracklets=True, poses=True, straightened=False)
        tracklet = CameraTracklet(cam_id=0, id=4, status=TrackingStatus.TRACKED, roi=Rect(0.1, 0.2, 0.3, 0.4), age=7, timestamp=1.5)
        box, points = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), np.full((17, 3), 0.5, dtype=np.float32)
        frame = FrameMetadata(1.5, FrameReadings(-30.0, 1.0, 1000, 100), 0.01, [tracklet], 0.033, {3: (box, points)}, 0.05)

        first = json.loads(info_line(info))
        first['later_info'] = [1, 2]
        first['depth_alignment']['later_alignment'] = 1.0
        lines = [json.dumps(first)]
        for number in range(2):
            values = json.loads(frame_line(number, frame))
            values['later_frame'] = 'x'
            values['readings']['later_reading'] = 5
            values['tracklets'][0]['later_tracklet'] = 5
            values['poses']['3']['later_pose'] = 5
            lines.append(json.dumps(values))
        with self.assertLogs('modules.recording.chunk', 'WARNING') as log:
            metadata = parse_metadata('\n'.join(lines))
            read = list(metadata.frames)

        self.assertEqual(metadata.info, info)
        self.assertEqual(len(read), 2)
        for got in read:
            self.assertEqual((got.timestamp, got.readings, got.video_latency, got.tracklet_latency, got.pose_latency),
                             (frame.timestamp, frame.readings, frame.video_latency, frame.tracklet_latency, frame.pose_latency))
            self.assertEqual(got.tracklets, [tracklet])
            assert got.poses is not None
            np.testing.assert_array_almost_equal(got.poses[3][0], box)
            np.testing.assert_array_almost_equal(got.poses[3][1], points)
        for name in ('later_info', 'later_alignment', 'later_frame', 'later_reading', 'later_tracklet', 'later_pose'):
            self.assertEqual(len([line for line in log.output if name in line]), 1, name)      # named once


class VersionTest(unittest.TestCase):
    INFO = ChunkInfo(320, 240, LENS, True, 60.0, straightened=False)

    def line(self, version: int | None) -> str:
        """The info line with `version`; without one for None."""
        values = info_values(self.INFO)
        del values['version']
        if version is not None:
            values['version'] = version
        return json.dumps(values) + '\n'

    def test_the_info_line_holds_the_version(self) -> None:
        self.assertEqual(json.loads(info_line(self.INFO))['version'], VERSION)
        self.assertEqual(VERSION, 2)

    def test_a_chunk_of_this_version_is_read(self) -> None:
        self.assertEqual(parse_metadata(self.line(VERSION)).info, self.INFO)

    def test_metadata_without_a_version_is_refused_with_the_converter_s_name(self) -> None:
        with self.assertRaisesRegex(VersionError, 'convert_recording'):
            parse_metadata(self.line(None))
        with self.assertRaisesRegex(VersionError, 'convert_recording'):
            tags_info({'width': '320', 'flip_h': 'True'})
        self.assertIsNone(tags_info({'encoder': 'Lavf62.4.100'}))        # a clip with none of the tags

    def test_a_higher_version_is_refused(self) -> None:
        with self.assertRaisesRegex(VersionError, 'version 3'):
            parse_metadata(self.line(3))
        with self.assertRaisesRegex(VersionError, 'version 3'):     # whatever its other fields are
            tags_info({'version': '3', 'width': '320'})

    def test_the_tags_version_is_read_with_the_info(self) -> None:
        tags = {name: value if isinstance(value, str) else json.dumps(value) if value is None or isinstance(value, (list, dict)) else str(value)
                for name, value in info_values(self.INFO).items()}
        self.assertEqual(tags['version'], '2')
        self.assertEqual(tags_info(tags), self.INFO)

    def test_a_refused_chunk_plays_nothing_and_says_why(self) -> None:
        for version, said in ((3, 'version 3'), (None, 'convert_recording')):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as root:
                take = Path(root) / 'take'
                take.mkdir()
                (take / '0_C_000.mp4').touch()
                (take / make_metadata_name(0, 0)).write_text(self.line(version) + frame_line(0, FrameMetadata(1.0)), encoding='utf-8')
                folder = RecordingFolder.find(Path(root))['take']
                stream = video.StreamInfo(320, 240, 60.0, 1, None, {})
                with patch('modules.recording.player.recording_folder.probe', return_value=stream), \
                        self.assertLogs('modules.recording.player.recording_folder', 'ERROR') as folder_log:
                    probed = folder.probe('.mp4')
                with self.assertLogs('modules.recording.player.chunk_readers', 'ERROR') as readers_log:
                    readers = ChunkReaders(folder, 0, 0, None, 1, [Track.VIDEO], lambda *_: None,
                                           Decoding(False, False, video.Hardware.CPU, 60.0, '.mp4'))
                self.assertEqual((probed.chunk_frames, probed.tracks), ([0], {Track.VIDEO}))
                self.assertEqual(readers.tracks, {})            # no reader
                self.assertIn(said, folder_log.output[0])
                self.assertIn(said, readers_log.output[0])


PARTS: int = 10         # frames in each part of a merged chunk


def write_parts(folder: Path, confidence: bool = True) -> tuple[Path, Path, Path | None, Path]:
    """A chunk's parts as the recorder leaves them in its temp folder: color, depth, the confidence when asked, and
    the metadata, `PARTS` frames each."""
    parts: dict[Track, Path] = {}
    writers = {Track.VIDEO: StreamWriter(video.ClipCodec.H264, video.Hardware.iGPU, 1),
               Track.DEPTH: StreamWriter(video.DEPTH_CODEC, video.DEPTH_HARDWARE, 1),
               Track.CONFIDENCE: StreamWriter(video.DEPTH_CODEC, video.DEPTH_HARDWARE, 1, b_frames=False)}
    if not confidence:
        del writers[Track.CONFIDENCE]
    for stream, writer in writers.items():
        parts[stream] = folder / make_file_name(0, stream, 0, '.mkv')
        writer.start(str(parts[stream]), 60.0)
    for i in range(PARTS):
        writers[Track.VIDEO].submit_frame(np.full((240, 320, 3), i * 20, np.uint8))
        writers[Track.DEPTH].submit_frame(np.full((300, 480), 1000 + i * 30, np.uint16))
        if confidence:
            writers[Track.CONFIDENCE].submit_frame(np.full((300, 480), 100 + i * 10, np.uint8))
    for writer in writers.values():
        writer.stop()
    metadata = folder / make_metadata_name(0, 0)
    metadata.write_text(info_line(ChunkInfo(320, 240, LENS, True, 60.0, None, True, True))
                        + ''.join(frame_line(i, FrameMetadata(i / 60.0)) for i in range(PARTS)), encoding='utf-8')
    return parts[Track.VIDEO], parts[Track.DEPTH], parts.get(Track.CONFIDENCE), metadata


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class MergeTest(unittest.TestCase):
    def test_three_parts_merge_into_one_chunk_in_their_order(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            color, depth, confidence, metadata = write_parts(root)
            output = root / make_chunk_name(0, 0)
            self.assertTrue(merge_chunk(color, depth, confidence, metadata, output))
            for track in IMAGE_TRACKS:
                self.assertEqual(video.probe(str(output), int(track)).frames, PARTS)
            self.assertEqual((video.probe(str(output), Track.CONFIDENCE).width, video.probe(str(output), Track.DEPTH).width), (480, 480))
            info = read_metadata(output).info
            assert info is not None
            self.assertTrue(info.confidence)
            self.assertEqual(video.probe(str(output)).tags['version'], '2')
            self.assertEqual(sorted(p.name for p in root.iterdir()), [output.name])     # the parts gone

    def test_what_a_crash_left_is_finished_with_its_three_parts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp' / 'take').mkdir(parents=True)
            write_parts(root / 'temp' / 'take')
            finish_unmerged([root / 'temp' / 'take'], root / 'recordings')
            chunk = root / 'recordings' / 'take' / make_chunk_name(0, 0)
            self.assertTrue(chunk.is_file())
            self.assertEqual(video.probe(str(chunk), Track.CONFIDENCE).frames, PARTS)

    def test_a_chunk_whose_confidence_is_missing_is_left_as_it_is(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp' / 'take').mkdir(parents=True)
            write_parts(root / 'temp' / 'take', confidence=False)        # its info line says it has one
            finish_unmerged([root / 'temp' / 'take'], root / 'recordings')
            self.assertFalse((root / 'recordings' / 'take' / make_chunk_name(0, 0)).exists())
            self.assertEqual(len(list((root / 'temp' / 'take').iterdir())), 3)


class FolderNameTest(unittest.TestCase):
    def test_two_recordings_started_in_one_second_get_two_folders(self) -> None:
        with tempfile.TemporaryDirectory() as parent:
            with patch('time.strftime', return_value='20261113-120000'):
                names: list[str] = []
                for _ in range(3):
                    names.append(make_folder_name('take', Path(parent)))
                    (Path(parent) / names[-1]).mkdir()
        self.assertEqual(names, ['20261113-120000_take', '20261113-120000_take-2', '20261113-120000_take-3'])


if __name__ == '__main__':
    unittest.main()
