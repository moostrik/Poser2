"""The OAK4 bring-up: the real backend on one device for a few seconds, reporting what arrives.

    .venv/Scripts/python scripts/oak4_probe.py [device_id] [-s SECONDS] [--fps FPS] [--resolution P720|P800|P1080|P2160]
        [--link USB|ETHERNET] [--grey] [--mirror] [--view-tilt T]
        [--no-model | --one-model | --two-models] [--depth NEURAL_288|NEURAL_384|NEURAL_480 | --no-depth]
        [--projector I] [--flood-light I] [--recording FOLDER [--image PATH]]

Lists the devices depthai sees, opens the first (or the one named) through `Camera` exactly as an
app would, and prints the frame rate, the frame type and size, the tracklets, with their keypoints
under a pose chain, the depth, and the readings (exposure readback, tilt and roll from the IMU, the
lens) at the end. With no flags it runs Deep Flow's setup: color at P720 and 60 fps, the detector
alone (`--no-model` leaves it out, `--one-model` and `--two-models` run a pose chain) and depth at
NEURAL_480. A failure names the depthai call, not an app.

With `--recording` the camera is fed the folder's first chunk from its in marker, decoded into memory as NV12 and handed
on at `--fps`, without depth: `WARM_UP` s, then `--seconds` measured. It reports the frames sent and back, the drops,
the messages with boxes and with keypoints a second, the join's counts and the latencies, and checks that each frame
back is the one sent, stamped with its send, and that the keypoints lie in their player's box; `--image` writes the
last frame with its boxes and keypoints.
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from threading import Thread

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.camera import CameraFrame, CameraResolution, CameraTracklet, CameraTracklets, ClipFrame, \
    ClipFrameCallback, ClipInfo, ClipInfoCallback, FrameType, ModelChain, SourceFrame  # noqa: E402
from modules.camera.oak4 import Camera, CameraLink, DepthModel, DepthSettings, Oak4CameraSettings, \
    get_device_list  # noqa: E402
from modules.recording import read_metadata  # noqa: E402
from modules.recording.player.recording_folder import read_in_out  # noqa: E402
from modules.utils import Broadcast, Waker  # noqa: E402
from modules.video import Hardware, StreamReader  # noqa: E402

logger = logging.getLogger(__name__)

WARM_UP: float = 3.0            # s fed before the measured stretch, while the models load
OPEN_WAIT: float = 60.0         # s the camera takes at most to open and be booted
CHECK_EVERY: int = 50           # frames from one frame back compared with the one sent to the next
MIN_SCORE: float = 0.5          # a keypoint scored lower is not expected in its player's box


class RecordingClips:
    """A `ClipSource`: a stretch of a recording's first chunk, in memory as NV12, its frames handed on at a rate of its
    own, each with the moment before and after its hand-over."""

    def __init__(self, folder: Path, fps: float, seconds: float) -> None:
        self.fps: float = fps
        chunk: Path = folder / '0_000.mkv'
        metadata = read_metadata(chunk)
        assert metadata.info is not None, f'{chunk} holds no info'
        self.info: ClipInfo = ClipInfo(0, metadata.info.straightened, metadata.frames[0].readings,
                                       (metadata.info.width, metadata.info.height), metadata.info.intrinsics,
                                       metadata.info.mirror)
        first: int = round(read_in_out(folder)[0] * len(metadata.frames))
        self.images: list[np.ndarray] = []
        reader = StreamReader(0, FrameType.VIDEO, lambda _c, _t, image, _chunk, _n: self.images.append(image), True,
                              Hardware.iGPU, fps=1000.0, nv12=True)
        reader.load(str(chunk), 0, first, first + round(seconds * fps))
        while not reader.is_loaded():
            time.sleep(0.01)
        reader.play()
        while reader.is_playing():
            time.sleep(0.01)
        reader.join()
        logger.info(f'{len(self.images)} frames of {folder.name} in memory, from frame {first}')
        self.sent: list[tuple[float, float]] = []       # each frame's moments before and after its hand-over, by number
        self._frame_callbacks: Broadcast[[ClipFrame]] = Broadcast(name='probe frame')
        self._info_callbacks: Broadcast[[ClipInfo]] = Broadcast(name='probe info')
        self._waker: Waker = Waker()
        self._stopped: bool = False
        self._thread: Thread = Thread(target=self._run, daemon=True)

    def add_frame_callback(self, callback: ClipFrameCallback) -> None:
        self._frame_callbacks.add_callback(callback)

    def add_info_callback(self, callback: ClipInfoCallback) -> None:
        self._info_callbacks.add_callback(callback)

    def hand_info(self) -> None:
        self._info_callbacks(self.info)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stopped = True
        self._waker.set()
        if self._thread.is_alive():
            self._thread.join(2.0)
        self._waker.close()

    @property
    def done(self) -> bool:
        return len(self.sent) == len(self.images)

    def _run(self) -> None:
        start: float = time.perf_counter()
        for number, image in enumerate(self.images):
            self._waker.wait(start + number / self.fps)
            if self._stopped:
                return
            before: float = time.perf_counter()
            self._frame_callbacks(ClipFrame(0, FrameType.VIDEO, image, None, None, None, None, SourceFrame(0, number)))
            self.sent.append((before, time.perf_counter()))


def spread(values: list[float]) -> str:
    """Durations (s) as their median, p95 and largest in ms."""
    if not values:
        return 'none'
    ms = np.asarray(values) * 1000.0
    return f'median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}, max {ms.max():.1f} ms'


def points_in_box(tracklet: CameraTracklet) -> tuple[int, int]:
    """Its keypoints scored `MIN_SCORE` or more: how many lie in its box, a tenth of it wider on each side, and how
    many there are."""
    assert tracklet.keypoints is not None
    points: np.ndarray = tracklet.keypoints[tracklet.keypoints[:, 2] >= MIN_SCORE]
    roi = tracklet.roi
    inside = ((points[:, 0] >= roi.x - 0.1 * roi.width) & (points[:, 0] <= roi.x + 1.1 * roi.width)
              & (points[:, 1] >= roi.y - 0.1 * roi.height) & (points[:, 1] <= roi.y + 1.1 * roi.height))
    return int(inside.sum()), len(points)


def draw(frame: CameraFrame, message: CameraTracklets, path: str) -> None:
    """The frame with the boxes and the keypoints of its message, as an image file."""
    image: np.ndarray = cv2.cvtColor(frame.image, cv2.COLOR_YUV2BGR_NV12)
    height, width = image.shape[:2]
    for tracklet in message.tracklets:
        roi = tracklet.roi
        cv2.rectangle(image, (round(roi.x * width), round(roi.y * height)),
                      (round((roi.x + roi.width) * width), round((roi.y + roi.height) * height)), (0, 255, 0), 2)
        for x, y, score in tracklet.keypoints if tracklet.keypoints is not None else ():
            cv2.circle(image, (round(float(x) * width), round(float(y) * height)), 5,
                       (0, 0, 255) if score >= MIN_SCORE else (255, 128, 0), -1)
    cv2.imwrite(path, image)


def probe_recording(settings: Oak4CameraSettings, folder: Path, seconds: float, image: str) -> int:
    """The camera fed `folder`: `WARM_UP` s, then `seconds` measured and reported."""
    clips = RecordingClips(folder, settings.fps, WARM_UP + seconds)
    camera = Camera(settings, clips=clips)
    frames: list[tuple[CameraFrame, bool]] = []         # each with whether its image was compared and differed
    messages: list[CameraTracklets] = []

    def on_frame(frame: CameraFrame) -> None:
        source: SourceFrame | None = frame.source_frame
        differs: bool = source is None or (source.number % CHECK_EVERY == 0
                                           and not np.array_equal(frame.image, clips.images[source.number]))
        frames.append((frame, differs))
    camera.add_frame_callback(on_frame)
    camera.add_tracklet_callback(messages.append)
    link: str = ''
    dropped: int = 0
    camera.start()
    try:
        clips.hand_info()
        deadline: float = time.perf_counter() + OPEN_WAIT
        while not camera.running and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.05)
        if not camera.running:
            logger.error('the camera did not open')
            return 1
        link = settings.readings.link
        clips.start()
        deadline = time.perf_counter() + 2.0 * (WARM_UP + seconds)
        while not clips.done and camera.is_alive() and time.perf_counter() < deadline:
            time.sleep(0.5)
            logger.info(f'sent {len(clips.sent)}, back {len(frames)}, {settings.readings.video_fps:.1f} fps, '
                        f'{len(messages)} tracklet messages, {settings.readings.tracker_fps:.1f}/s, '
                        f'cpu {settings.readings.cpu:.0f} %, {settings.readings.temperature:.0f} C')
        time.sleep(0.5)                                 # what is on its way
        dropped = settings.readings.dropped_clips
    finally:
        clips.stop()
        camera.stop()
        camera.join(5.0)
    if not frames:
        logger.error('no frame came back')
        return 1

    warm: int = round(WARM_UP * settings.fps)           # the first frame measured
    span: float = clips.sent[-1][0] - clips.sent[warm][0] + 1.0 / settings.fps     # each measured frame with its period
    since: float = clips.sent[warm][0]
    back = [(frame, frame.source_frame.number) for frame, _ in frames if frame.source_frame is not None]
    measured = [(frame, number) for frame, number in back if number >= warm]
    late = [message for message in messages if message.timestamp >= since]
    boxed = [message for message in late if message.tracklets]
    pointed = [message for message in boxed if any(t.keypoints is not None for t in message.tracklets)]
    logger.info(f'RESULT {settings.model_chain.name} on {folder.name}, link {link}, {span:.1f} s measured after {WARM_UP:.0f} s')
    logger.info(f'RESULT sent {len(clips.sent)}, {(len(clips.sent) - warm) / span:.2f}/s; back {len(frames)}, '
                f'{len(measured) / span:.2f}/s; dropped_clips {dropped}')
    logger.info(f'RESULT messages {len(late) / span:.2f}/s, with boxes {len(boxed) / span:.2f}/s, with keypoints {len(pointed) / span:.2f}/s')
    logger.info(f'RESULT send to arrival: frames {spread([f.arrival - f.timestamp for f, _ in measured if f.arrival is not None])}; '
                f'messages {spread([m.arrival - m.timestamp for m in late if m.arrival is not None])}')
    if camera.keypoint_join is not None:
        logger.info(f'RESULT keypoint join: {camera.keypoint_join.joined} joined, {camera.keypoint_join.dropped} dropped')
    off = [frame.timestamp - clips.sent[number][0] for frame, number in back
           if not clips.sent[number][0] - 0.001 <= frame.timestamp <= clips.sent[number][1] + 0.001]
    logger.info(f'RESULT stamps: {len(back) - len(off)} of {len(back)} frames stamped with their send'
                + (f', the others off by {min(off) * 1000:.2f} to {max(off) * 1000:.2f} ms' if off else ''))
    stamps: set[float] = {frame.timestamp for frame, _ in frames}
    logger.info(f'RESULT messages with the stamp of a frame back: {sum(m.timestamp in stamps for m in messages)} of {len(messages)}')
    logger.info(f'RESULT numbers: {sum(b[1] > a[1] for a, b in zip(back, back[1:]))} of {len(back) - 1} rise; '
                f'{sum(differs for _, differs in frames)} frames back differ from the frame sent, one in {CHECK_EVERY} compared')
    counts = [points_in_box(t) for message in pointed for t in message.tracklets if t.keypoints is not None]
    if counts:
        logger.info(f'RESULT keypoints scored {MIN_SCORE} or more in their box: {sum(i for i, _ in counts)} of {sum(n for _, n in counts)}')
    by_stamp: dict[float, CameraFrame] = {frame.timestamp: frame for frame, _ in frames}
    shown = [message for message in pointed or boxed if message.timestamp in by_stamp]
    if image and shown:
        draw(by_stamp[shown[-1].timestamp], shown[-1], image)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='stream one OAK4 through the oak4 backend and report')
    parser.add_argument('device_id', nargs='?', default='', help='device id or IP; the first found when left out')
    parser.add_argument('-s', '--seconds', type=float, default=10.0)
    parser.add_argument('--fps', type=float, default=60.0)
    parser.add_argument('--resolution', choices=[r.name for r in CameraResolution], default=CameraResolution.P720.name)
    parser.add_argument('--link', choices=[l.name for l in CameraLink], default=CameraLink.USB.name)
    parser.add_argument('--grey', action='store_true', help='grey frames off the color sensor')
    parser.add_argument('--depth', choices=[m.name for m in DepthModel], default=DepthModel.NEURAL_480.name)
    parser.add_argument('--no-depth', action='store_true', help='no depth on the device')
    parser.add_argument('--projector', type=float, default=0.0, help='dot projector brightness, 0 to 1')
    parser.add_argument('--flood-light', type=float, default=0.0, help='IR flood light brightness, 0 to 1')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--view-tilt', type=float, default=None, help='turn the tilt correction on, the view at this tilt (°)')
    parser.add_argument('--recording', default='', help='feed the camera this recording folder at --fps, without depth')
    parser.add_argument('--image', default='', help='with --recording, write the last frame with its boxes and keypoints here')
    chain = parser.add_mutually_exclusive_group()
    chain.add_argument('--no-model', action='store_true', help='frames only, no model on the device')
    chain.add_argument('--one-model', action='store_true', help='one pose model: boxes and keypoints')
    chain.add_argument('--two-models', action='store_true', help='the detector and the pose model on each crop')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s %(name)s: %(message)s')

    devices: list[str] = get_device_list(verbose=True)
    if not devices:
        logger.error('no device found: is the camera on USB, or on the switch with PoE+?')
        return 1
    settings = Oak4CameraSettings()
    settings.device_id = args.device_id or devices[0]
    settings.fps = args.fps
    settings.resolution = CameraResolution[args.resolution]
    settings.ethernet_resolution = CameraResolution[args.resolution]
    settings.link = CameraLink[args.link]
    settings.color = not args.grey
    settings.ir_lights.dot_projector = args.projector
    settings.ir_lights.flood_light = args.flood_light
    settings.mirror = args.mirror
    settings.tilt_correction = args.view_tilt is not None
    settings.view_tilt = args.view_tilt or 0.0
    settings.model_chain = (ModelChain.OFF if args.no_model else ModelChain.ONE_MODEL if args.one_model
                            else ModelChain.TWO_MODELS if args.two_models else ModelChain.DETECTOR)
    settings.initialize()
    if args.recording:
        return probe_recording(settings, Path(args.recording), args.seconds, args.image)
    depth: DepthSettings | None = None
    if not args.no_depth:
        depth = DepthSettings(depth_model=DepthModel[args.depth])
        depth.initialize()

    frames: list[CameraFrame] = []
    depths: list[CameraFrame] = []
    tracklets: list[list[CameraTracklet]] = []
    camera = Camera(settings, depth=depth)
    camera.add_frame_callback(lambda frame: (frames if frame.kind == FrameType.VIDEO else depths).append(frame))
    camera.add_tracklet_callback(lambda message: tracklets.append(message.tracklets))
    camera.start()
    started: float = time.perf_counter()
    video_latency: list[float] = []
    tracker_latency: list[float] = []
    depth_latency: list[float] = []
    video_fps: float = 0.0              # the last live ones: closing the camera clears the readings
    depth_fps: float = 0.0
    while time.perf_counter() - started < args.seconds and camera.is_alive():
        time.sleep(0.5)
        video_fps, depth_fps = settings.readings.video_fps, settings.readings.depth_fps
        video_latency.append(settings.readings.video_latency)
        tracker_latency.append(settings.readings.tracker_latency)
        depth_latency.append(settings.readings.depth_latency)
        logger.info(f'{len(frames)} frames, {settings.readings.video_fps:.1f} fps, {settings.readings.video_latency:.1f} ms, '
                    f'{len(tracklets)} tracklet messages, {settings.readings.tracker_fps:.1f}/s, {settings.readings.tracker_latency:.1f} ms, '
                    f'{len(depths)} depth frames, {settings.readings.depth_fps:.1f} fps, {settings.readings.depth_latency:.1f} ms, '
                    f'exposure {settings.sensor.exposure} us iso {settings.sensor.iso}, '
                    f'tilt {settings.readings.tilt_measured:+.1f} roll {settings.readings.roll_measured:+.1f}, '
                    f'cpu {settings.readings.cpu:.0f} % memory {settings.readings.memory:.0f} % {settings.readings.temperature:.0f} C, '
                    f'link {settings.readings.link}')
    camera.stop()
    camera.join(5.0)

    if not frames:
        logger.error('no frame arrived')
        return 1
    first: CameraFrame = frames[0]
    settled_video, settled_tracker = video_latency[len(video_latency) // 2:], tracker_latency[len(tracker_latency) // 2:]
    logger.info(f'capture to arrival, second half of the run: frames mean {sum(settled_video) / len(settled_video):.1f} ms, '
                f'max {max(settled_video):.1f}; boxes mean {sum(settled_tracker) / len(settled_tracker):.1f} ms, max {max(settled_tracker):.1f}')
    if depths:
        settled_depth = depth_latency[len(depth_latency) // 2:]
        depth_gaps = [b.timestamp - a.timestamp for a, b in zip(depths, depths[1:])]
        valid: float = float((depths[-1].image > 0).mean()) * 100.0
        logger.info(f'{len(depths)} depth frames of {depths[-1].image.shape} {depths[-1].image.dtype}, {valid:.1f} % valid; '
                    f'{depth_fps:.1f} fps, worst gap {max(depth_gaps, default=0.0) * 1000:.1f} ms, '
                    f'latency mean {sum(settled_depth) / len(settled_depth):.1f} ms, max {max(settled_depth):.1f}')
    gaps = [b.timestamp - a.timestamp for a, b in zip(frames, frames[1:])]
    logger.info(f'{len(frames)} frames of {first.image.shape} {first.image.dtype}; '
                f'{video_fps:.1f} fps average, worst gap {max(gaps) * 1000:.1f} ms' if gaps else 'one frame')
    people = [t for message in tracklets for t in message]
    with_points = [t for t in people if t.keypoints is not None]
    if people:
        sample = with_points[-1] if with_points else people[-1]
        logger.info(f'{len(people)} tracklets in {len(tracklets)} messages, {len(with_points)} with keypoints; '
                    f'last: id {sample.id} {sample.status.name} box {sample.roi.x:.2f},{sample.roi.y:.2f} '
                    f'{sample.roi.width:.2f}x{sample.roi.height:.2f}'
                    + (f', keypoints {sample.keypoints.shape} scores {sample.keypoints[:, 2].min():.2f}..'
                       f'{sample.keypoints[:, 2].max():.2f}' if sample.keypoints is not None else ''))
    elif not args.no_model:
        logger.info('no tracklet arrived: nobody in view, or the model did not run')
    if camera.keypoint_join is not None:
        logger.info(f'two-model chain: {camera.keypoint_join.joined} frames joined, {camera.keypoint_join.dropped} dropped incomplete')
    logger.info(f'lens: field {settings.readings.fov_factory:.1f} deg; '
                f'tilt {settings.readings.tilt_measured:+.1f} roll {settings.readings.roll_measured:+.1f} deg')
    return 0


if __name__ == '__main__':
    sys.exit(main())
