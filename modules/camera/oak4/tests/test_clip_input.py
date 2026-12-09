"""An OAK4 fed a recording: a played capture's color goes into the clip queue as packed NV12, stamped with its capture
and numbered; it comes back with its own tilt, sensor and source frame; its recorded depth goes out with it; the first open
waits for the recording, and a paused player reopens nothing. Runs without a device (a fake queue), on a depthai 3
install (`.venv`)."""

import time
import unittest
from dataclasses import asdict
from threading import Thread
from typing import cast
from unittest.mock import MagicMock, patch

import depthai as dai
import numpy as np

from modules.camera import COLOR_TRACK, CONFIDENCE_TRACK, DEPTH_TRACK, IMU_TRACK, SENSOR_TRACK, CameraFrame, CameraSettings, \
    CameraTrackCodec, CameraTracklets, DepthAlignment, FrameType, ImuReading, ImuSettings, SensorReading, depth_codes, imu_row, \
    sensor_row
from modules.camera.oak4 import DepthSettings, Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.oak4.camera import Camera
from modules.camera.oak4.clip_input import CLIP_WINDOW, ClipInput, FRAME_STREAM, WARP_STREAM
from modules.camera.oak4.messages import packed_nv12
from modules.recording import Capture, LineSample, Picture, SourceFrame, TrackHeader
from modules.utils import DropWarning

CAMERA: str = 'modules.camera.oak4.camera'
SIZE: tuple[int, int] = (16, 8)
OFFSET: float = 2.25        # perf_counter less depthai's clock
LENS: list[list[float]] = [[20.0, 0.0, 8.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]]
ALIGNMENT: DepthAlignment = DepthAlignment(LENS, LENS, SIZE, np.eye(4).tolist())


class FakeQueue:
    def __init__(self) -> None:
        self.sent: list[dai.ImgFrame] = []

    def send(self, msg: dai.ImgFrame) -> None:
        self.sent.append(msg)


def nv12(first: int = 0) -> np.ndarray:
    return (np.arange(16 * 12) + first).astype(np.uint8).reshape(12, 16)


def imu(tilt: float, roll: float = 0.0) -> ImuReading:
    return ImuReading(tilt, roll)


def sensor(read: ImuReading | None) -> SensorReading | None:
    """The sensor's reading that comes with a tilt in these tests."""
    return SensorReading(8000 + round(read.tilt), 400) if read is not None else None


def clip(number: int = 0, image: np.ndarray | None = None, cam_id: int = 0, read: ImuReading | None = None,
         timestamp: float = 12.5) -> CameraFrame:
    """A decoded recorded color frame, as the feed hands it to its clip input."""
    picture: np.ndarray = nv12() if image is None else image
    return CameraFrame(cam_id, FrameType.VIDEO, picture, timestamp, nv12=picture.ndim == 2, imu=read, sensor=sensor(read),
                       source_frame=SourceFrame(2, number), straightened=False)


def depth_clip(number: int) -> CameraFrame:
    return CameraFrame(0, FrameType.DEPTH, np.full((4, 6), number, np.uint16), 12.5, straightened=False)


def headers(straightened: bool | None = False, mirror: bool = False, depth: bool = False) -> dict[str, TrackHeader]:
    """The camera's tracks of a recording, with their info."""
    infos = {COLOR_TRACK: {'width': SIZE[0], 'height': SIZE[1], 'intrinsics': LENS, 'mirror': mirror, 'straightened': straightened},
             DEPTH_TRACK: {'alignment': asdict(ALIGNMENT), 'step': 3}}
    return {h.name: h.with_info(infos.get(h.name, {})) for h in CameraTrackCodec(depth).headers}


def depth_mm(number: int) -> int:
    """A recorded depth's millimeters, whole codes."""
    return (1000 + number) * 3


def capture(number: int = 0, image: np.ndarray | None = None, cam_id: int = 0, read: ImuReading | None = None,
            held: dict[str, TrackHeader] | None = None, color: bool = True, depth: bool = False) -> Capture:
    """A played capture of a recording: its color with its tilt and sensor, and its depth with its confidence."""
    pictures: dict[str, Picture] = {}
    lines: dict[str, LineSample] = {}
    if color:
        picture: np.ndarray = nv12() if image is None else image
        pictures[COLOR_TRACK] = Picture(picture, picture.ndim == 2)
        lines[IMU_TRACK] = LineSample(12.5, 0.03, [imu_row(read)])
        lines[SENSOR_TRACK] = LineSample(12.5, 0.03, [sensor_row(sensor(read))])
    if depth:
        pictures[DEPTH_TRACK] = Picture(depth_codes(np.full((4, 6), depth_mm(number), np.uint16)))
        pictures[CONFIDENCE_TRACK] = Picture(np.full((4, 6), 200, np.uint8))
    return Capture(cam_id, 12.5, SourceFrame(2, number), pictures, {name: 0.03 for name in pictures}, lines,
                   held if held is not None else headers())


def info(straightened: bool | None = False, mirror: bool = False, cam_id: int = 0, depth: bool = False) -> Capture:
    """A recording's first capture, which the feed takes its info from."""
    return capture(cam_id=cam_id, held=headers(straightened, mirror, depth))


class ClipInputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.queue = FakeQueue()
        self.clip_drops = DropWarning('Camera 0', 'clips')
        self.input = ClipInput(self.queue, SIZE, LENS, 0, OFFSET, self.clip_drops)

    def test_a_frame_goes_in_as_it_comes_back_unpadded(self) -> None:
        self.input.send(clip(image=nv12(3)))
        sent = self.queue.sent[0]
        self.assertEqual((sent.getType(), sent.getWidth(), sent.getHeight()), (dai.ImgFrame.Type.NV12, 16, 8))
        self.assertEqual((sent.getStride(), sent.getPlaneHeight()), (16, 8))
        self.assertEqual((sent.fb.p1Offset, sent.fb.p2Offset, sent.fb.p3Offset), (0, 128, 128))
        np.testing.assert_array_equal(packed_nv12(sent), nv12(3))

    def test_both_its_stamps_are_its_capture_on_depthai_s_clock(self) -> None:
        self.input.send(clip())
        sent = self.queue.sent[0]
        self.assertAlmostEqual(sent.getTimestamp().total_seconds(), 12.5 - OFFSET, places=6)
        self.assertEqual(sent.getTimestamp(), sent.getTimestampDevice())

    def test_after_a_catch_up_the_stamps_still_rise(self) -> None:
        captures: list[float] = [10.0, 10.02, 10.54, 10.56]         # the play's clock moved half a second on
        for number, captured in enumerate(captures):
            self.input.send(clip(number, timestamp=captured))
        stamps: list[float] = [sent.getTimestamp().total_seconds() for sent in self.queue.sent]
        np.testing.assert_allclose(np.diff(stamps), np.diff(captures), atol=1e-6)

    def test_each_frame_is_numbered_from_0(self) -> None:
        for _ in range(3):
            self.input.send(clip())
        self.assertEqual([sent.getSequenceNum() for sent in self.queue.sent], [0, 1, 2])

    def test_it_carries_the_recording_s_lens_and_size(self) -> None:
        self.input.send(clip())
        transformation = self.queue.sent[0].getTransformation()
        self.assertEqual(transformation.getSize(), SIZE)
        np.testing.assert_allclose(transformation.getIntrinsicMatrix(), LENS)

    def test_a_frame_back_has_its_own_and_those_before_it_are_not_waited_for(self) -> None:
        for number in range(3):
            self.input.send(clip(number, read=imu(float(number))))
        taken = self.input.take(1)
        assert taken is not None
        self.assertEqual((taken.source_frame, taken.imu, taken.sensor), (SourceFrame(2, 1), imu(1.0), sensor(imu(1.0))))
        self.assertIsNone(self.input.take(0))
        self.assertIsNotNone(self.input.take(2))
        self.assertEqual(self.input._out, {})

    def test_past_the_window_the_newest_frames_out_and_their_depths_wait(self) -> None:
        total: int = CLIP_WINDOW + 5
        for number in range(total):
            self.input.send(clip(number))
            self.input.put_depth(depth_clip(number))
        newest: list[int] = list(range(total - CLIP_WINDOW, total))
        self.assertEqual(list(self.input._out), newest)
        self.assertEqual(list(self.input._depths), newest)

    def test_a_frame_of_another_size_or_layout_warns_once_and_is_not_sent(self) -> None:
        with self.assertLogs('modules.camera.oak4.clip_input', 'WARNING') as logs:
            self.input.send(clip(image=np.zeros((24, 32), np.uint8)))
            self.input.send(clip(image=np.zeros((8, 16, 3), np.uint8)))
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self.queue.sent, [])
        self.assertEqual(self.clip_drops.total, 2)
        self.input.send(clip())
        self.assertEqual(self.queue.sent[0].getSequenceNum(), 0)

    def test_a_gap_in_the_numbers_back_counts_the_frames_dropped(self) -> None:
        with self.assertLogs('modules.camera.oak_device.sequence_gaps', 'INFO'):
            self.assertEqual(self.input.returned.count(1), 1)
        self.assertEqual(self.input.returned.count(4), 2)


class ClipCameraTest(unittest.TestCase):
    def camera(self, recording: Capture, models: bool = False,
               depth: DepthSettings | None = None) -> tuple[Camera, FakeQueue, list[CameraFrame]]:
        """A camera fed `recording`, with a pipeline or none, with `depth` or none, open as far as its clip input."""
        sensor = Oak4SensorSettings()
        camera = Camera(CameraSettings(), depth=depth, clips=MagicMock(), pipeline=MagicMock() if models else None, device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=sensor, reprojection=Oak4ReprojectionSettings())
        camera.feed._info_callback(recording)
        camera._set_resolution(sensor.resolution)
        camera._read_frame_lens()
        queue = FakeQueue()
        camera.feed.input = ClipInput(queue, camera.frame_size, LENS, 0, camera._clock_offset, camera.clip_drops)
        camera.running = True
        frames: list[CameraFrame] = []
        camera.add_frame_callback(frames.append)
        return camera, queue, frames

    def test_only_its_own_video_frames_go_to_the_open_device(self) -> None:
        camera, queue, _ = self.camera(info())
        camera.feed._capture_callback(capture(cam_id=1))
        camera.feed._capture_callback(capture(color=False, depth=True))
        camera.feed._capture_callback(capture())
        camera.running = False
        camera.feed._capture_callback(capture())
        self.assertEqual(len(queue.sent), 1)

    def test_each_frame_back_goes_on_with_its_own_tilt_sensor_and_source_frame(self) -> None:
        camera, queue, frames = self.camera(info(mirror=True))
        camera.feed._capture_callback(capture(0, nv12(0), read=imu(1.0)))
        camera.feed._capture_callback(capture(1, nv12(1), read=imu(2.0)))
        camera.feed._capture_callback(capture(2, nv12(2)))
        for sent in queue.sent:
            camera._video_callback('video', sent)
        self.assertEqual([(f.imu, f.sensor) for f in frames], [(imu(1.0), sensor(imu(1.0))), (imu(2.0), sensor(imu(2.0))), (None, None)])
        self.assertEqual([f.source_frame for f in frames], [SourceFrame(2, n) for n in range(3)])
        self.assertTrue(all(f.mirror and f.nv12 for f in frames))
        np.testing.assert_allclose(frames[0].intrinsics, LENS)  # pyright: ignore[reportArgumentType]
        np.testing.assert_array_equal(frames[2].image, nv12(2))

    def test_a_frame_s_recorded_tilt_and_roll_straighten_it_and_the_rotation_alone_without(self) -> None:
        camera, queue, frames = self.camera(info())
        for number, read in enumerate((imu(10.0, 2.0), imu(20.0, 3.0), None)):
            camera.feed._capture_callback(capture(number, read=read))
            camera._video_callback('video', queue.sent[-1])
        self.assertEqual([f.reprojection.tilt if f.reprojection is not None else None for f in frames], [-10.0, -20.0, None])
        self.assertEqual([f.reprojection.roll if f.reprojection is not None else None for f in frames], [-2.0, -3.0, None])
        camera.update(1.0)
        self.assertIsNone(camera.status().deviation)        # the last frame came without a reading

    def test_a_straightened_recording_s_frames_carry_no_reprojection(self) -> None:
        for straightened in (True, None):
            camera, queue, frames = self.camera(info(straightened))
            camera.feed._capture_callback(capture(read=imu(10.0)))
            camera._video_callback('video', queue.sent[0])
            self.assertIsNone(frames[0].reprojection)

    def with_models(self, recording: Capture) -> tuple[Camera, FakeQueue, list[CameraFrame]]:
        """The same, with a pipeline: the camera straightens its models' copy itself."""
        return self.camera(recording, models=True)

    def test_with_models_each_frame_goes_in_with_the_warp_of_its_own_reading(self) -> None:
        camera, queue, frames = self.with_models(info(mirror=True))
        expected: list[np.ndarray] = []
        corrections: list = []
        for number, read in enumerate((imu(10.0, 2.0), imu(20.0, 3.0), None)):
            camera.feed._capture_callback(capture(number, read=read))
            expected.append(camera._color_warp().matrix(SIZE))
            corrections.append(camera.tilt_correction.reprojection)
        groups = [cast(dai.MessageGroup, sent) for sent in queue.sent]
        self.assertEqual([cast(dai.ImgFrame, group[FRAME_STREAM]).getSequenceNum() for group in groups], [0, 1, 2])
        self.assertFalse(np.allclose(expected[0], expected[1]))
        for group in groups:                                        # both in one message: they drop together
            self.assertIsInstance(group[WARP_STREAM], dai.ImageManipConfig)
        self.assertTrue(all(camera.feed.input is not None and out.reprojection is not None
                            for out in list(camera.feed.input._out.values())[:2]))
        for group in groups:
            camera._video_callback('video', cast(dai.ImgFrame, group[FRAME_STREAM]))
        for frame, correction in zip(frames, corrections, strict=True):     # its own, though a newer one was sent since
            self.assertIs(frame.reprojection, correction)
            self.assertEqual((frame.mirror, frame.straightened, frame.intrinsics), (True, False, LENS))

    def test_with_models_a_straight_recording_gets_no_warp(self) -> None:
        camera, queue, frames = self.with_models(info(True))
        self.assertFalse(camera.warps)
        camera.feed._capture_callback(capture(read=imu(10.0)))
        self.assertIsInstance(queue.sent[0], dai.ImgFrame)
        camera._video_callback('video', queue.sent[0])
        self.assertEqual((frames[0].reprojection, frames[0].mirror, frames[0].straightened, frames[0].intrinsics),
                         (None, False, True, LENS))

    def test_what_its_models_find_is_in_the_straight_image_whatever_the_recording(self) -> None:
        for recording in (info(), info(True), info(None)):
            camera, _, _ = self.camera(recording, models=True)
            found: list[CameraTracklets] = []
            camera.add_tracklet_callback(found.append)
            camera._emit_tracklets([], 1.0, 1.0, None)
            self.assertTrue(found[0].straightened)

    def test_without_models_a_raw_recording_s_frames_are_not_straight(self) -> None:
        camera, queue, frames = self.camera(info())
        camera.feed._capture_callback(capture(read=imu(10.0)))
        camera._video_callback('video', queue.sent[0])
        self.assertFalse(frames[0].straightened)

    def fed_depth(self, models: bool = False, depth: bool = True,
                  group: bool = True) -> tuple[Camera, FakeQueue, list[CameraFrame]]:
        """A camera fed a recording that holds `depth` or not, with a depth group or none."""
        return self.camera(info(mirror=True, depth=depth), models,
                           DepthSettings() if group else None)

    @staticmethod
    def send(camera: Camera, number: int, color: bool = True, depth: bool = True) -> None:
        """A recorded frame as the player hands it: its color, then its depth, with one source frame."""
        held: dict[str, TrackHeader] = headers(mirror=True, depth=True)
        if color:
            camera.feed._capture_callback(capture(number, read=imu(10.0 + number), held=held))
        if depth:
            camera.feed._capture_callback(capture(number, held=held, color=False, depth=True))

    @staticmethod
    def back(camera: Camera, queue: FakeQueue, sequence: int) -> None:
        message = queue.sent[sequence]
        camera._video_callback('video', message if isinstance(message, dai.ImgFrame) else
                               cast(dai.ImgFrame, cast(dai.MessageGroup, message)[FRAME_STREAM]))

    def test_a_depth_goes_out_after_its_color_with_its_stamp_and_its_correction(self) -> None:
        for models in (False, True):
            camera, queue, frames = self.fed_depth(models)
            for number in range(3):
                self.send(camera, number)
            self.assertEqual(frames, [])
            for number in range(3):
                self.back(camera, queue, number)
            self.assertEqual([f.kind for f in frames], [FrameType.VIDEO, FrameType.DEPTH] * 3)
            for color, depth, number in zip(frames[::2], frames[1::2], range(3), strict=True):
                assert color.reprojection is not None and depth.confidence is not None
                self.assertEqual(color.reprojection.tilt, -(10.0 + number))
                self.assertIs(depth.reprojection, color.reprojection)
                self.assertEqual((depth.timestamp, depth.mirror, depth.straightened, depth.alignment), (color.timestamp, True, False, ALIGNMENT))
                self.assertEqual((int(depth.image[0, 0]), int(depth.confidence[0, 0])), (depth_mm(number), 200))
            self.assertEqual((camera.depth_drops.total, camera.clip_drops.total), (0, 0))

    def test_a_color_dropped_takes_its_depth_with_it(self) -> None:
        camera, queue, frames = self.fed_depth()
        for number in range(3):
            self.send(camera, number)
        self.back(camera, queue, 0)
        self.back(camera, queue, 2)
        self.assertEqual([int(f.image[0, 0]) for f in frames if f.kind == FrameType.DEPTH], [depth_mm(0), depth_mm(2)])
        self.assertEqual((camera.depth_drops.total, camera.clip_drops.total), (0, 1))

    def test_a_depth_that_comes_after_its_color_goes_out_at_once(self) -> None:
        camera, queue, frames = self.fed_depth()
        self.send(camera, 0, depth=False)
        self.back(camera, queue, 0)
        self.send(camera, 0, color=False)
        self.assertEqual([f.kind for f in frames], [FrameType.VIDEO, FrameType.DEPTH])
        self.assertEqual(frames[0].timestamp, frames[1].timestamp)
        self.send(camera, 1)
        self.back(camera, queue, 1)
        self.assertEqual(camera.depth_drops.total, 0)

    def test_a_color_without_a_depth_counts_where_the_recording_holds_depth(self) -> None:
        for held, count in ((True, 1), (False, 0)):
            camera, queue, _ = self.fed_depth(depth=held)
            self.send(camera, 0, depth=False)
            self.send(camera, 1)
            for number in range(2):
                self.back(camera, queue, number)
            self.assertEqual(camera.depth_drops.total, count)

    def test_at_a_loop_a_source_frame_comes_again_and_each_depth_is_its_own_color_s(self) -> None:
        camera, queue, frames = self.fed_depth()
        for number in (0, 1, 0, 1):
            self.send(camera, number)
        for sequence in range(4):
            self.back(camera, queue, sequence)
        self.assertEqual([int(f.image[0, 0]) for f in frames if f.kind == FrameType.DEPTH], [depth_mm(n) for n in (0, 1, 0, 1)])
        self.assertEqual([f.timestamp for f in frames[::2]], [f.timestamp for f in frames[1::2]])

    def test_a_color_not_sent_has_its_depth_not_sent(self) -> None:
        camera, queue, frames = self.fed_depth()
        self.send(camera, 0)
        with self.assertLogs('modules.camera.oak4.clip_input', 'WARNING'):
            camera.feed._capture_callback(capture(1, np.zeros((24, 32), np.uint8)))
        self.send(camera, 1, color=False)
        self.back(camera, queue, 0)
        self.assertEqual([int(f.image[0, 0]) for f in frames if f.kind == FrameType.DEPTH], [depth_mm(0)])

    def test_without_a_depth_group_no_depth_goes_out(self) -> None:
        camera, queue, frames = self.fed_depth(group=False)
        self.send(camera, 0)
        self.back(camera, queue, 0)
        self.assertEqual([f.kind for f in frames], [FrameType.VIDEO])

    def test_fed_its_neural_depth_runs_as_live_and_is_dropped(self) -> None:
        camera = Camera(CameraSettings(), depth=DepthSettings(), clips=MagicMock(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings())
        depth = camera.depth
        assert depth is not None
        depth.open(camera._clock_offset, fed=True)
        output, config = MagicMock(), MagicMock()
        depth.link(output, config)                          # the pipeline's Neural Depth stage
        output.createOutputQueue.return_value.addCallback.assert_called_once_with(depth.drop)
        self.assertFalse(depth.enabled)                     # no video frame waits for the camera's own depth
        config.createInputQueue.assert_not_called()         # its filters stay unsent

    def test_the_frames_dropped_count_since_the_start(self) -> None:
        camera, queue, _ = self.camera(info())
        for _ in range(4):
            camera.feed._capture_callback(capture())
        for number in (0, 2, 3):
            camera._video_callback('video', queue.sent[number])
        self.assertEqual((camera.clip_drops.total, camera.clip_drops.stage), (1, 'Camera 0'))


class FakeOpenCamera(Camera):
    """Opens without a device, its clip input the test's."""

    def __init__(self, clip_input: MagicMock) -> None:
        super().__init__(CameraSettings(), device=Oak4DeviceSettings(), imu=ImuSettings(), sensor=Oak4SensorSettings(), reprojection=Oak4ReprojectionSettings(), clips=MagicMock())
        self.test_input: MagicMock = clip_input
        self.opens: int = 0

    def _open(self) -> bool:
        self.opens += 1
        self.feed.input = self.test_input
        return True

    def _close(self) -> None:
        pass


@patch(f'{CAMERA}.RETRY_INTERVAL', 0.001)
class ClipOpenTest(unittest.TestCase):
    def run_for(self, camera: FakeOpenCamera, seconds: float) -> None:
        thread = Thread(target=camera.run)
        thread.start()
        time.sleep(seconds)
        camera.stop()
        thread.join(2.0)
        self.assertFalse(thread.is_alive())

    def test_the_first_open_waits_for_the_clip_info_and_a_stop_ends_the_wait(self) -> None:
        camera = FakeOpenCamera(MagicMock())
        camera.feed._info_callback(info(cam_id=1))
        self.run_for(camera, 0.05)
        self.assertEqual(camera.opens, 0)

    def test_a_paused_player_reopens_nothing(self) -> None:
        camera = FakeOpenCamera(MagicMock())
        camera.feed._info_callback(info())
        self.run_for(camera, 0.2)
        self.assertEqual(camera.opens, 1)


if __name__ == '__main__':
    unittest.main()
