"""A chunk's layout: its headers and the recording's info, captures and line tracks written and read back, a missing number, its version, its
file names; its picture tracks finished from the fragmented files into plain `.mp4`s, also after a crash; a folder of
the layout before; a recording's folder name."""

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from modules import video
from modules.recording import CaptureRole, TrackHeader, line_header, picture_header
from modules.recording.chunk import CAPTURES, VERSION, ChunkFiles, ChunkInfo, ChunkWriter, LineTrack, RefusedError, VersionError, \
    capture_columns, capture_line, cell, csv_line, finish_chunk, finish_unfinished, headers_text, held_headers, line_columns, \
    make_folder_name, make_track_name, older_layout, parse_captures, parse_headers, parse_name, read_captures, read_float, \
    read_info, read_line_track, read_optional_int, row_lines, track_of
from modules.recording.player.chunk_readers import ChunkReaders, Decoding
from modules.recording.player.recording_folder import RecordingFolder
from modules.recording.tests.recordings import IGPU_RECORDS
from modules.video import Fidelity, PixelFormat, StreamWriter

COLOR: TrackHeader = picture_header('color', CaptureRole.COMPLETES, PixelFormat.COLOR, Fidelity.RECORDER).with_info({'width': 320})
DEPTH: TrackHeader = picture_header('depth', CaptureRole.COMPLETES, PixelFormat.GRAY12, Fidelity.LOSSY, 10)
POSES: TrackHeader = line_header('poses', CaptureRole.FOLLOWS, ('track_id', 'x', 'label'))
INFO: ChunkInfo = ChunkInfo(60.0, (COLOR, DEPTH, POSES))


def captures_text(*lines: tuple[int, float, dict[str, float | None]]) -> str:
    return csv_line(capture_columns(INFO)) + ''.join(capture_line(INFO, *line) for line in lines)


class LinesTest(unittest.TestCase):
    def test_the_captures_read_back_with_each_track_s_latency(self) -> None:
        captures = parse_captures(INFO, captures_text((0, 1.5, {'color': 0.02, 'depth': 0.05, 'poses': 0.07}),
                                                      (1, 1.52, {'color': 0.021}),                 # its depth never came
                                                      (2, 1.54, {'color': None, 'depth': None})))  # no latency was recorded
        self.assertEqual([(c.frame, c.timestamp, c.latencies) for c in captures.lines],
                         [(0, 1.5, {'color': 0.02, 'depth': 0.05, 'poses': 0.07}), (1, 1.52, {'color': 0.021}),
                          (2, 1.54, {'color': None, 'depth': None})])

    def test_a_line_track_reads_back_each_capture_s_rows(self) -> None:
        text = (csv_line(line_columns(POSES)) + row_lines(POSES, 0, 1.5, [{'track_id': 3, 'x': 0.25, 'label': 'a, "b"'},
                                                                          {'track_id': 4, 'x': math.nan}]))
        track = LineTrack(POSES, text)
        captures = parse_captures(INFO, captures_text((0, 1.5, {'color': 0.02, 'poses': 0.05}), (1, 1.52, {'color': 0.02, 'poses': None}),
                                                      (2, 1.54, {'color': 0.02})))
        first, nobody, not_run = (track.sample(line) for line in captures.lines)
        assert first is not None and nobody is not None
        self.assertEqual((first.timestamp, first.latency), (1.5, 0.05))
        self.assertEqual([(row['track_id'], row['x'], row['label']) for row in first.rows], [('3', '0.25', 'a, "b"'), ('4', '', '')])
        self.assertEqual((nobody.latency, nobody.rows), (None, []))       # ran, with nobody in it
        self.assertIsNone(not_run)                                          # did not run

    def test_a_row_cut_off_by_a_crash_ends_the_list(self) -> None:
        text = captures_text((0, 1.5, {'color': 0.02})) + '1,1.52,1,0.0'
        with self.assertLogs('modules.recording.chunk', 'WARNING'):
            captures = parse_captures(INFO, text)
        self.assertEqual(len(captures.lines), 1)
        track = LineTrack(POSES, csv_line(line_columns(POSES)) + '0,1.5,3,0.2')     # its last cell cut off
        self.assertEqual(track.rows(0), [])

    def test_captures_of_other_columns_hold_none(self) -> None:
        with self.assertLogs('modules.recording.chunk', 'WARNING'):
            captures = parse_captures(INFO, 'frame,timestamp\n0,1.5\n')
        self.assertEqual(list(captures.lines), [])

    def test_the_headers_held_are_every_track_s(self) -> None:
        self.assertEqual(list(held_headers(INFO)), ['color', 'depth', 'poses'])
        self.assertEqual(held_headers(None), {})


class CellTest(unittest.TestCase):
    def test_a_missing_number_is_an_empty_cell_and_read_as_nan(self) -> None:
        self.assertEqual([cell(v) for v in (math.nan, None, 1.5, 3, True, False, 'a')], ['', '', '1.5', '3', '1', '0', 'a'])
        self.assertTrue(math.isnan(read_float('')))
        self.assertEqual(read_float('1.5'), 1.5)
        self.assertIsNone(read_optional_int(''))
        self.assertEqual(read_optional_int('4'), 4)

    def test_a_capture_time_comes_back_exactly(self) -> None:
        captures = parse_captures(INFO, captures_text((0, 234081.8201616, {'color': 0.012345678901})))
        self.assertEqual((captures.lines[0].timestamp, captures.lines[0].latencies['color']), (234081.8201616, 0.012345678901))


class HeadersTest(unittest.TestCase):
    def test_the_headers_hold_the_version_the_fps_and_every_track(self) -> None:
        values = json.loads(headers_text(INFO))
        self.assertEqual((values['version'], values['fps']), (VERSION, 60.0))
        self.assertEqual(VERSION, 2)
        info = parse_headers(headers_text(INFO))
        self.assertEqual(info, INFO)
        self.assertEqual(info.pictures, (COLOR, DEPTH))
        self.assertEqual(info.lines[0].columns, ('track_id', 'x', 'label'))
        self.assertEqual(info.pictures[0].info, {'width': 320})

    def test_the_recording_s_info_reads_back_and_is_left_out_when_empty(self) -> None:
        facts = {'timing': 'estimated', 'start_unix': 1765200000.123, 'chunks': [{'frames': [230, 229, 231]}]}
        info = parse_headers(headers_text(ChunkInfo(60.0, (COLOR, POSES), facts)))
        self.assertEqual((info.info, info.headers), (facts, (COLOR, POSES)))
        self.assertNotIn('info', json.loads(headers_text(INFO)))
        self.assertEqual(parse_headers(headers_text(INFO)).info, {})

    def test_headers_of_another_version_or_none_are_refused(self) -> None:
        values = json.loads(headers_text(INFO))
        for version, said in ((None, 'no version'), (3, 'version 3'), (VERSION + 1, f'version {VERSION + 1}')):
            with self.subTest(version=version), self.assertRaisesRegex(VersionError, said):
                parse_headers(json.dumps({**values, 'version': version} if version is not None else
                                         {k: v for k, v in values.items() if k != 'version'}))

    def test_a_refused_chunk_plays_nothing_and_says_why(self) -> None:
        for text, said in ((json.dumps({**json.loads(headers_text(INFO)), 'version': VERSION + 1}), f'version {VERSION + 1}'),
                           ('{"version": 2, "fps"', 'does not read')):
            with self.subTest(said=said), tempfile.TemporaryDirectory() as root:
                take = Path(root) / 'take'
                take.mkdir()
                files = ChunkFiles(take, 0, 0)
                files.picture('color').touch()
                files.headers.write_text(text, encoding='utf-8')
                folder = RecordingFolder.find(Path(root))['take']
                with self.assertLogs('modules.recording.player.recording_folder', 'ERROR') as folder_log:
                    probed = folder.probe()
                with self.assertLogs('modules.recording.player.chunk_readers', 'ERROR') as readers_log:
                    readers = ChunkReaders(folder, 0, 0, None, 1, [COLOR], lambda *_: None,
                                           Decoding(False, False, video.Hardware.CPU, 60.0))
                self.assertEqual((probed.chunk_frames, probed.headers), ([0], {}))
                self.assertEqual(readers.tracks, {})            # no reader
                self.assertIn(said, folder_log.output[0])
                self.assertIn(said, readers_log.output[0])
                self.assertTrue(issubclass(VersionError, RefusedError))


class NameTest(unittest.TestCase):
    def test_a_track_s_file_and_the_chunk_s_files(self) -> None:
        self.assertEqual(make_track_name(1, 'color', 2, '.mp4'), '1_color_002.mp4')
        self.assertEqual(parse_name('1_color_002'), (1, 2))
        self.assertIsNone(parse_name('1_002'))
        self.assertIsNone(parse_name('in_out'))
        self.assertEqual(track_of('1_dense_flow_002'), 'dense_flow')
        files = ChunkFiles(Path('take'), 0, 1)
        self.assertEqual([p.name for p in (files.picture('depth'), files.line('poses'), files.captures, files.headers)],
                         ['0_depth_001.mp4', '0_poses_001.csv', '0_captures_001.csv', '0_headers_001.json'])


PARTS: int = 10         # captures in a chunk's parts


def write_parts(folder: Path, depth: bool = True) -> ChunkFiles:
    """A chunk's parts as the recorder leaves them in its temp folder: its color and, when asked, its depth picture
    tracks, fragmented, its headers (which name both), its captures and its poses, `PARTS` captures each."""
    files = ChunkFiles(folder, 0, 0)
    writers: dict[str, StreamWriter] = {'color': StreamWriter(PixelFormat.COLOR, Fidelity.RECORDER, video.Hardware.iGPU, 1,
                                                              codec=video.ClipCodec.H264)}
    if depth:
        writers['depth'] = StreamWriter(PixelFormat.GRAY12, Fidelity.LOSSY, video.Hardware.iGPU, 1, 10)
    for name, writer in writers.items():
        writer.start(str(files.picture(name)), 60.0)
    rows = ChunkWriter(files, 60.0, INFO.headers)
    for i in range(PARTS):
        writers['color'].submit_frame(np.full((240, 320, 3), i * 20, np.uint8))
        if depth:
            writers['depth'].submit_frame(np.full((300, 480), 1000 + i * 30, np.uint16))
        rows.write(i / 60.0, {'poses': [{'track_id': 3, 'x': 0.5}]}, {'color': 0.02, 'depth': 0.05, 'poses': 0.07}, {})
    rows.close()
    for writer in writers.values():
        writer.stop()
    return files


def codec_tag(path: Path) -> str:
    args = ['-select_streams', 'v:0', '-show_entries', 'stream=codec_tag_string', '-of', 'csv=p=0', str(path)]
    out, _ = video.popen(args, subprocess.DEVNULL, subprocess.PIPE, command=video.FFPROBE).communicate(timeout=20)
    return out.decode().strip()


@unittest.skipUnless(IGPU_RECORDS, 'the iGPU encodes no recorded picture')
class FinishTest(unittest.TestCase):
    def test_the_parts_finish_as_plain_mp4s_and_their_rows(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp').mkdir()
            (root / 'out').mkdir()
            parts = write_parts(root / 'temp')
            self.assertTrue(finish_chunk(parts, root / 'out'))
            output = ChunkFiles(root / 'out', 0, 0)
            for name in ('color', 'depth'):
                self.assertEqual(video.probe(str(output.picture(name))).frames, PARTS)
            self.assertEqual(video.probe(str(output.picture('depth'))).width, 480)
            self.assertEqual(codec_tag(output.picture('depth')), 'hvc1')
            captures = read_captures(output)
            self.assertEqual((captures.info, len(captures.lines)), (INFO, PARTS))
            self.assertEqual(captures.lines[3].latencies, {'color': 0.02, 'depth': 0.05, 'poses': 0.07})
            poses = read_line_track(output, POSES)
            assert poses is not None
            sample = poses.sample(captures.lines[3])
            assert sample is not None
            self.assertEqual(sample.rows[0]['x'], '0.5')
            self.assertEqual(list((root / 'temp').iterdir()), [])        # the parts gone

    def test_what_a_crash_left_is_finished(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp' / 'take').mkdir(parents=True)
            write_parts(root / 'temp' / 'take')
            finish_unfinished([root / 'temp' / 'take'], root / 'recordings')
            output = ChunkFiles(root / 'recordings' / 'take', 0, 0)
            self.assertEqual(video.probe(str(output.picture('depth'))).frames, PARTS)
            self.assertIsNotNone(read_info(output))
            self.assertFalse((root / 'temp' / 'take').exists())

    def test_a_fragmented_track_cut_off_keeps_its_fragments_before(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / 'temp').mkdir()
            (root / 'out').mkdir()
            parts = write_parts(root / 'temp', depth=False)
            color = parts.picture('color')
            color.write_bytes(color.read_bytes()[:color.stat().st_size * 2 // 3])
            self.assertTrue(finish_chunk(parts, root / 'out'))
            frames = video.probe(str(ChunkFiles(root / 'out', 0, 0).picture('color'))).frames
            self.assertTrue(0 < frames < PARTS, frames)

    def test_a_chunk_without_headers_got_no_capture_and_its_parts_go(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            files = ChunkFiles(root, 0, 0)
            ChunkWriter(files, 60.0, INFO.headers).close()
            self.assertTrue(finish_chunk(files, root / 'out'))
            self.assertEqual(list(root.iterdir()), [])


class OlderLayoutTest(unittest.TestCase):
    def test_a_folder_of_the_layout_before_is_left_out_and_named(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            for name, files in (('mkv', ['0_000.mkv']), ('mp4', ['0_color_000.mp4', '0_captures_000.jsonl']),
                                ('new', ['0_color_000.mp4', '0_captures_000.csv']), ('clip', ['0_C_000.mp4'])):
                (Path(root) / name).mkdir()
                for file in files:
                    (Path(root) / name / file).touch()
            with self.assertLogs('modules.recording.player.recording_folder', 'WARNING') as logs:
                found = RecordingFolder.find(Path(root))
            self.assertEqual(sorted(found), ['clip', 'new'])
            self.assertTrue(older_layout(Path(root) / 'mkv'))
            self.assertEqual(len(logs.output), 2)
            self.assertIn('convert_recording', logs.output[0])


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
