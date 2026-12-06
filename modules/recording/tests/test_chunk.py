"""A chunk's layout: its captures and line tracks written and read back, its tags, its version, its file names; its
picture and line tracks merged into one `.mkv`, and finished after a crash; a recording's folder name."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules import video
from modules.recording import CaptureRole, LineSample, TrackHeader, line_header, picture_header
from modules.recording.chunk import CAPTURES, LINE_SUFFIX, PICTURE_SUFFIX, VERSION, ChunkInfo, RefusedError, VersionError, \
    capture_line, finish_unmerged, header_line, held_headers, info_line, line_beside, make_chunk_name, make_folder_name, \
    make_track_name, merge_chunk, number, parse_captures, parse_line_track, parse_name, read_captures, read_line_track, \
    read_number, sample_line, tag_values, tags_headers, track_of
from modules.recording.player.chunk_readers import ChunkReaders, Decoding
from modules.recording.player.recording_folder import RecordingFolder
from modules.video import Fidelity, PixelFormat, StreamWriter

COLOR: TrackHeader = picture_header('color', CaptureRole.COMPLETES, PixelFormat.COLOR, Fidelity.RECORDER).with_info({'width': 320})
DEPTH: TrackHeader = picture_header('depth', CaptureRole.COMPLETES, PixelFormat.GRAY12, Fidelity.LOSSY, 10)
MASK: TrackHeader = picture_header('mask', CaptureRole.FOLLOWS, PixelFormat.GRAY, Fidelity.LOSSY)
POSES: TrackHeader = line_header('poses', CaptureRole.FOLLOWS)
INFO: ChunkInfo = ChunkInfo(60.0, (COLOR, DEPTH))


class LinesTest(unittest.TestCase):
    def test_the_captures_read_back_with_each_picture_s_latency(self) -> None:
        text = (info_line(INFO) + capture_line(0, 1.5, {'color': 0.02, 'depth': 0.05})
                + capture_line(1, 1.52, {'color': 0.021})                 # its depth never came
                + capture_line(2, 1.54, {'color': None, 'depth': None}))  # no latency was recorded
        captures = parse_captures(text)
        self.assertEqual(captures.info, INFO)
        assert captures.info is not None
        self.assertEqual(captures.info.pictures[0].info, {'width': 320})
        self.assertEqual([(c.frame, c.timestamp, c.latencies) for c in captures.lines],
                         [(0, 1.5, {'color': 0.02, 'depth': 0.05}), (1, 1.52, {'color': 0.021}),
                          (2, 1.54, {'color': None, 'depth': None})])

    def test_a_line_track_reads_back_its_header_and_samples(self) -> None:
        text = (header_line(POSES) + sample_line(LineSample(1.5, 0.05, {'3': {'box': [0.1, 0.2, 0.3, 0.4]}}))
                + sample_line(LineSample(1.54, None, {})))
        track = parse_line_track(text)
        assert track is not None
        self.assertEqual(track.header, POSES)
        self.assertEqual(list(track.samples), [LineSample(1.5, 0.05, {'3': {'box': [0.1, 0.2, 0.3, 0.4]}}), LineSample(1.54, None, {})])
        self.assertEqual(track.at(1.54), LineSample(1.54, None, {}))
        self.assertIsNone(track.at(1.52))                                  # a sample that never came

    def test_a_line_track_without_its_header_is_none(self) -> None:
        with self.assertLogs('modules.recording.chunk', 'WARNING'):
            self.assertIsNone(parse_line_track(json.dumps({'version': VERSION, 'name': 'poses'}) + '\n'))

    def test_a_line_track_without_a_version_is_refused(self) -> None:
        with self.assertRaisesRegex(VersionError, 'convert_recording'):
            parse_line_track(sample_line(LineSample(1.5, 0.05, {})))

    def test_a_line_cut_off_by_a_crash_ends_the_list(self) -> None:
        text = info_line(INFO) + capture_line(0, 1.5, {'color': 0.02}) + '{"frame": 1, "timest'
        with self.assertLogs('modules.recording.chunk', 'WARNING'):
            captures = parse_captures(text)
        self.assertEqual(len(captures.lines), 1)

    def test_captures_without_their_info_line_hold_none(self) -> None:
        with self.assertLogs('modules.recording.chunk', 'WARNING'):
            captures = parse_captures('{"frame": 0')
        self.assertEqual((captures.info, list(captures.lines)), (None, []))

    def test_the_headers_held_are_the_pictures_and_the_line_tracks(self) -> None:
        captures = parse_captures(info_line(INFO))
        track = parse_line_track(header_line(POSES))
        assert track is not None
        self.assertEqual(list(held_headers(captures, {'poses': track})), ['color', 'depth', 'poses'])


class MissingNumberTest(unittest.TestCase):
    def test_a_missing_number_is_written_as_null_and_read_as_nan(self) -> None:
        self.assertIsNone(number(math.nan))
        self.assertEqual(number(1.5), 1.5)
        self.assertTrue(math.isnan(read_number(None)))
        self.assertEqual(read_number(1.5), 1.5)

    def test_the_writer_refuses_a_nan(self) -> None:
        with self.assertRaises(ValueError):
            sample_line(LineSample(1.0, None, [math.nan]))
        with self.assertRaises(ValueError):
            capture_line(0, math.nan, {})


class TagsTest(unittest.TestCase):
    def test_the_tags_hold_the_version_the_fps_and_every_track_s_header(self) -> None:
        tags = tag_values(INFO, [POSES])
        self.assertEqual((tags['version'], tags['fps']), (str(VERSION), '60.0'))
        held = tags_headers(tags)
        self.assertEqual(held, [COLOR, DEPTH, POSES])
        assert held is not None
        self.assertEqual(held[0].info, {'width': 320})

    def test_a_clip_with_none_of_the_tags_holds_no_headers(self) -> None:
        self.assertIsNone(tags_headers({'encoder': 'Lavf62.4.100'}))

    def test_tags_of_another_version_are_refused(self) -> None:
        with self.assertRaisesRegex(VersionError, 'convert_recording'):
            tags_headers({'version': '2', 'tracks': '[]'})
        with self.assertRaisesRegex(VersionError, f'version {VERSION + 1}'):
            tags_headers({'version': str(VERSION + 1), 'tracks': '[]'})


class NameTest(unittest.TestCase):
    def test_a_track_s_file_a_chunk_s_file_and_the_line_beside_a_clip(self) -> None:
        self.assertEqual(make_track_name(1, 'color', 2, '.mp4'), '1_color_002.mp4')
        self.assertEqual(make_chunk_name(1, 2), '1_002.mkv')
        self.assertEqual(parse_name('1_color_002'), (1, 2))
        self.assertEqual(parse_name('1_002'), (1, 2))
        self.assertIsNone(parse_name('in_out'))
        self.assertEqual(track_of('1_dense_flow_002'), 'dense_flow')
        self.assertIsNone(track_of('1_002'))
        self.assertEqual(line_beside(Path('take') / '0_color_001.mp4', 'poses'), Path('take') / '0_poses_001.jsonl')


class VersionTest(unittest.TestCase):
    def line(self, version: int | None) -> str:
        """The info line with `version`; without one for None."""
        values = json.loads(info_line(INFO))
        del values['version']
        if version is not None:
            values['version'] = version
        return json.dumps(values) + '\n'

    def test_the_info_line_holds_the_version(self) -> None:
        self.assertEqual(json.loads(info_line(INFO))['version'], VERSION)
        self.assertEqual(VERSION, 3)
        self.assertEqual(json.loads(header_line(POSES))['version'], VERSION)

    def test_a_chunk_of_this_version_is_read(self) -> None:
        self.assertEqual(parse_captures(self.line(VERSION)).info, INFO)

    def test_an_older_chunk_is_refused_with_the_converter_s_name(self) -> None:
        for version in (None, 2):
            with self.subTest(version=version), self.assertRaisesRegex(VersionError, 'convert_recording'):
                parse_captures(self.line(version))

    def test_a_higher_version_is_refused(self) -> None:
        with self.assertRaisesRegex(VersionError, f'version {VERSION + 1}'):
            parse_captures(self.line(VERSION + 1))

    def test_a_refused_chunk_plays_nothing_and_says_why(self) -> None:
        for version, said in ((VERSION + 1, f'version {VERSION + 1}'), (2, 'convert_recording')):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as root:
                take = Path(root) / 'take'
                take.mkdir()
                (take / '0_color_000.mp4').touch()
                (take / make_track_name(0, CAPTURES, 0, LINE_SUFFIX)).write_text(
                    self.line(version) + capture_line(0, 1.0, {'color': None}), encoding='utf-8')
                folder = RecordingFolder.find(Path(root))['take']
                stream = video.StreamInfo(320, 240, 60.0, 1, None, {})
                with patch('modules.recording.player.recording_folder.probe', return_value=stream), \
                        self.assertLogs('modules.recording.player.recording_folder', 'ERROR') as folder_log:
                    probed = folder.probe()
                with self.assertLogs('modules.recording.player.chunk_readers', 'ERROR') as readers_log:
                    readers = ChunkReaders(folder, 0, 0, None, 1, [COLOR], lambda *_: None,
                                           Decoding(False, False, video.Hardware.CPU, 60.0))
                self.assertEqual((probed.chunk_frames, probed.headers), ([0], {}))
                self.assertEqual(readers.tracks, {})            # no reader
                self.assertIn(said, folder_log.output[0])
                self.assertIn(said, readers_log.output[0])
                self.assertTrue(issubclass(VersionError, RefusedError))


PARTS: int = 10         # captures in each part of a merged chunk


def write_parts(folder: Path, depth: bool = True) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """A chunk's parts as the recorder leaves them in its temp folder: its color and, when asked, its depth picture
    tracks, its captures (whose info names both) and a poses line track, `PARTS` captures each."""
    writers: dict[str, StreamWriter] = {'color': StreamWriter(PixelFormat.COLOR, Fidelity.RECORDER, video.Hardware.iGPU, 1,
                                                              codec=video.ClipCodec.H264)}
    if depth:
        writers['depth'] = StreamWriter(PixelFormat.GRAY12, Fidelity.LOSSY, video.Hardware.iGPU, 1, 10)
    pictures: list[tuple[str, Path]] = []
    for name, writer in writers.items():
        pictures.append((name, folder / make_track_name(0, name, 0, PICTURE_SUFFIX)))
        writer.start(str(pictures[-1][1]), 60.0)
    for i in range(PARTS):
        writers['color'].submit_frame(np.full((240, 320, 3), i * 20, np.uint8))
        if depth:
            writers['depth'].submit_frame(np.full((300, 480), 1000 + i * 30, np.uint16))
    for writer in writers.values():
        writer.stop()
    captures = folder / make_track_name(0, CAPTURES, 0, LINE_SUFFIX)
    captures.write_text(info_line(INFO) + ''.join(capture_line(i, i / 60.0, {'color': 0.02, 'depth': 0.05}) for i in range(PARTS)),
                        encoding='utf-8')
    poses = folder / make_track_name(0, 'poses', 0, LINE_SUFFIX)
    poses.write_text(header_line(POSES) + ''.join(sample_line(LineSample(i / 60.0, 0.05, {})) for i in range(PARTS)), encoding='utf-8')
    return pictures, [(CAPTURES, captures), ('poses', poses)]


@unittest.skipUnless(video.available() and video.encoder_works(video.Hardware.iGPU), 'no iGPU encoder')
class MergeTest(unittest.TestCase):
    def test_the_parts_merge_into_one_chunk_its_streams_titled_and_its_lines_attached(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            pictures, lines = write_parts(root)
            output = root / make_chunk_name(0, 0)
            self.assertTrue(merge_chunk(pictures, lines, output))
            for name in ('color', 'depth'):
                self.assertEqual(video.probe(str(output), name).frames, PARTS)
            self.assertEqual(video.probe(str(output), 'depth').width, 480)
            captures = read_captures(output)
            self.assertEqual((captures.info, len(captures.lines)), (INFO, PARTS))
            self.assertEqual(captures.lines[3].latencies, {'color': 0.02, 'depth': 0.05})
            poses = read_line_track(output, 'poses')
            assert poses is not None
            self.assertEqual((poses.header, len(poses.samples)), (POSES, PARTS))
            self.assertIsNone(read_line_track(output, 'tracklets'))
            self.assertEqual(tags_headers(video.probe(str(output)).tags), [COLOR, DEPTH, POSES])
            self.assertEqual(sorted(p.name for p in root.iterdir()), [output.name])     # the parts gone

    def test_what_a_crash_left_is_finished_with_its_parts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp' / 'take').mkdir(parents=True)
            write_parts(root / 'temp' / 'take')
            finish_unmerged([root / 'temp' / 'take'], root / 'recordings')
            chunk = root / 'recordings' / 'take' / make_chunk_name(0, 0)
            self.assertTrue(chunk.is_file())
            self.assertEqual(video.probe(str(chunk), 'depth').frames, PARTS)
            self.assertIsNotNone(read_line_track(chunk, 'poses'))
            self.assertFalse((root / 'temp' / 'take').exists())

    def test_a_chunk_whose_picture_track_is_missing_is_left_as_it_is(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp' / 'take').mkdir(parents=True)
            write_parts(root / 'temp' / 'take', depth=False)        # its info names a depth track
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
