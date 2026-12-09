"""The converter (`scripts/convert_recording.py`) on a version 2 recording from before its tracks were split, written
here as that recorder wrote it: a color clip, a `readings` track and the tracklets and players with their boxes as
`x, y, width, height`. The readings come back as the `imu`, `sensor` and `source` tracks, the boxes renamed, the
captures and the pictures as they were; the source stays as it was, and a second run skips it."""

import tempfile
import unittest
from pathlib import Path

from modules.camera import (COLOR_TRACK, IMU_TRACK, PLAYERS_TRACK, SENSOR_TRACK, SOURCE_TRACK, TRACKLETS_TRACK, ImuReading,
                            SensorReading, line_imu, line_sensor)
from modules.recording import CaptureRole, ChunkFiles, ChunkWriter, Row, line_header, picture_header, read_captures, \
    read_info, read_line_samples, read_stream
from modules.recording.tests.test_converter import make_clip
from modules.video import Fidelity, PixelFormat, available

from scripts.convert_recording import READINGS, convert, recordings

COUNT: int = 6
OLD_TRACKLET: tuple[str, ...] = ('id', 'status', 'x', 'y', 'width', 'height', 'age', 'track_id')
OLD_PLAYER: tuple[str, ...] = ('slot', 'track_id', 'status', 'x', 'y', 'width', 'height', 'player_timestamp', 'created_at',
                               'last_active')
READING_COLUMNS: tuple[str, ...] = ('tilt', 'roll', 'exposure', 'iso', 'source_chunk', 'source_frame')
HEADERS = [picture_header(COLOR_TRACK, CaptureRole.COMPLETES, PixelFormat.COLOR, Fidelity.RECORDER),
           line_header(READINGS, CaptureRole.COMPLETES, READING_COLUMNS),
           line_header(TRACKLETS_TRACK, CaptureRole.FOLLOWS, OLD_TRACKLET),
           line_header(PLAYERS_TRACK, CaptureRole.FOLLOWS, OLD_PLAYER)]


def write_before_split(folder: Path, fed: bool) -> None:
    """A recording of one camera's chunk of `COUNT` frames as the recorder before the split wrote it; frame 2 has nobody
    in it, frame 4 no reading; `fed`: each frame read with its source frame."""
    folder.mkdir(parents=True)
    files = ChunkFiles(folder, 0, 0)
    make_clip(files.picture(COLOR_TRACK), COUNT)
    writer = ChunkWriter(files, 30.0, HEADERS, {'app': 'test'})
    try:
        for i in range(COUNT):
            reading: Row = {'tilt': -30.0 + i, 'roll': 1.0, 'exposure': 1000 + i, 'iso': 100,
                            'source_chunk': 3 if fed else None, 'source_frame': 40 + i if fed else None}
            box: Row = {'x': 0.1, 'y': 0.2, 'width': 0.3, 'height': 0.4}
            rows: dict[str, list[Row]] = {READINGS: [reading] if i != 4 else [],
                                          TRACKLETS_TRACK: [{'id': 5, 'status': 1, **box, 'age': i, 'track_id': 2}] if i != 2 else [],
                                          PLAYERS_TRACK: [{'slot': 0, 'track_id': 2, 'status': 1, **box, 'player_timestamp': i / 30,
                                                           'created_at': 0.0, 'last_active': i / 30}] if i != 2 else []}
            writer.write(i / 30, rows, {COLOR_TRACK: 0.01, READINGS: 0.01, TRACKLETS_TRACK: 0.02, PLAYERS_TRACK: 0.02},
                         {COLOR_TRACK: {'width': 64, 'height': 48, 'mirror': False, 'straightened': True}})
    finally:
        writer.close()
    (folder / 'in_out.json').write_text('{"in": 0.0, "out": 1.0}', encoding='utf-8')


@unittest.skipUnless(available(), 'ffmpeg is not installed')
class ConvertBeforeSplitTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root: Path = Path(folder.name)

    def converted(self, fed: bool) -> tuple[Path, ChunkFiles]:
        source = self.root / 'recordings' / 'take'
        write_before_split(source, fed)
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        target = convert(source, self.root / 'converted')
        assert target is not None
        self.assertEqual({p.name: p.read_bytes() for p in source.iterdir()}, before)
        self.assertIsNone(convert(source, self.root / 'converted'))
        self.assertEqual((target / 'in_out.json').read_bytes(), before['in_out.json'])
        return source, ChunkFiles(target, 0, 0)

    def test_the_readings_become_the_imu_and_sensor_tracks(self) -> None:
        source, files = self.converted(fed=False)
        info = read_info(files)
        assert info is not None
        self.assertEqual([h.name for h in info.headers], [COLOR_TRACK, IMU_TRACK, SENSOR_TRACK, TRACKLETS_TRACK, PLAYERS_TRACK])
        self.assertEqual(info.info['app'], 'test')
        imus = read_line_samples(files, IMU_TRACK)
        sensors = read_line_samples(files, SENSOR_TRACK)
        assert imus is not None and sensors is not None
        self.assertEqual([line_imu(s) for s in imus], [ImuReading(-30.0 + i, 1.0) if i != 4 else None for i in range(COUNT)])
        self.assertEqual([line_sensor(s) for s in sensors], [SensorReading(1000 + i, 100) if i != 4 else None for i in range(COUNT)])
        self.assertAlmostEqual(imus[0].latency or 0.0, 0.01)
        self.assertFalse(files.line(SOURCE_TRACK).exists())
        self.assertEqual(read_stream(files.picture(COLOR_TRACK)), read_stream(ChunkFiles(source, 0, 0).picture(COLOR_TRACK)))
        before, after = read_captures(ChunkFiles(source, 0, 0)), read_captures(files)
        self.assertEqual([line.timestamp for line in after.lines], [line.timestamp for line in before.lines])

    def test_the_boxes_are_renamed(self) -> None:
        _, files = self.converted(fed=False)
        for name in (TRACKLETS_TRACK, PLAYERS_TRACK):
            samples = read_line_samples(files, name)
            assert samples is not None
            self.assertEqual([len(s.rows) for s in samples], [0 if i == 2 else 1 for i in range(COUNT)])
            row = samples[0].rows[0]
            self.assertEqual((row['box_x'], row['box_y'], row['box_width'], row['box_height']), ('0.1', '0.2', '0.3', '0.4'))
            self.assertNotIn('x', row)

    def test_a_fed_recording_keeps_its_source_frames(self) -> None:
        _, files = self.converted(fed=True)
        sources = read_line_samples(files, SOURCE_TRACK)
        assert sources is not None
        self.assertEqual([[(r['chunk'], r['number']) for r in s.rows] for s in sources],
                         [[('3', str(40 + i))] if i != 4 else [] for i in range(COUNT)])

    def test_a_folder_of_recordings_lists_those_it_reads(self) -> None:
        write_before_split(self.root / 'recordings' / 'take', fed=False)
        (self.root / 'recordings' / 'other').mkdir()
        self.assertEqual(recordings(self.root / 'recordings'), [self.root / 'recordings' / 'take'])


if __name__ == '__main__':
    unittest.main()
