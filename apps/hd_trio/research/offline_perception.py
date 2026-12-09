"""hd_trio's PC perception run offline over a recording: every frame of every camera, one set after the other, through
the stages hd_trio runs live (the person detector, an OC-SORT tracker per camera, the player selector, the box
predictor, the crop step, RTMPose-L and RVM), wired as `apps/hd_trio/main.py` wires them, with hd_trio's settings file
and models, each model run on every set. Each set is taken by this thread through perception, then each model is
settled before the next stage, so no item is dropped and a rerun makes the same results. The stages are made anew
for each recording, as each remembers earlier frames (the trackers, the selector, the segmenter's memories).

What the stages make is handed to hd_trio's codecs, which write the `tracklets`, `players`, `poses`,
`segmentation_masks` and `segmentation_boxes` tracks at each frame's capture; the recording's captures and headers
are then written anew, the tracks it held kept, each of these tracks marked come, its latency empty. The poses' and the
masks' headers name the models and the commit. A recording of one chunk per camera, as `scripts/convert_recording.py` makes.

    .venv-oakd/Scripts/python -m apps.hd_trio.research.offline_perception RECORDING [RECORDING ...] [--settings umu] [--frames N]

In hd_trio's venv, from the repository's root, where the settings file's model folder is.
"""

import logging
import shutil
import time
from argparse import ArgumentParser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from modules.camera import CameraFrame, CameraTracklets, FrameType, TrackletTrackCodec, frame_size
from modules.perception import GpuImage, ImageUpload, Masks, Perception, PersonDetectorModel, PersonSegmenterModel, \
    PlayerSelector, PoseDetectorModel, PoseTrackCodec, BoxPredictor, Crop, CropStep, person, pose, segmentation
from modules.pose import FrameDict
from modules.recording import Captures, ChunkFiles, ChunkWriter, LineTrack, Row, Sample, TrackCodec, TrackHeader, TrackKind, \
    finish_chunk, read_captures, read_line_track
from modules.settings import SettingsStore
from modules.tracker import OcSortTracker
from modules.video import StreamWriter

from apps.hd_trio.main import CAM_PLAYERS, DATA_PATH, SQUARE
from apps.hd_trio.settings import Settings

from .provenance import commit

logger = logging.getLogger(__name__)

WORK: str = '.offline'              # the folder in the recording the new files are written in, moved out when whole
CHUNK: int = 0                      # a converted recording's one chunk
SETTLE_WAIT: float = 60.0           # s a model may take on one set before the pass gives up


@dataclass
class CameraOutput:
    """One camera's tracks as the pass makes them: each line track's rows by frame (a frame in it: the track ran),
    the frames whose masks picture came, and the masks' writer."""
    timestamps: list[float]
    frames: dict[float, int]
    writer: StreamWriter
    empty: np.ndarray               # the masks picture of nobody
    rows: dict[str, dict[int, list[Row]]] = field(default_factory=dict)
    pictures: set[int] = field(default_factory=set)
    written: int = 0                # mask pictures handed to the writer

    def fill_to(self, frame: int) -> None:
        """Empty pictures up to `frame`, so the masks' frame n stays capture n."""
        while self.written < frame:
            self.writer.submit_frame(self.empty)
            self.written += 1

    def add_picture(self, frame: int, picture: np.ndarray) -> None:
        self.fill_to(frame)
        self.writer.submit_frame(picture)
        self.written += 1
        self.pictures.add(frame)


class OfflinePass:
    """The stages of one settings file, made for one recording; see the module docstring."""

    def __init__(self, settings_name: str) -> None:
        self.settings = Settings()
        SettingsStore(f'{DATA_PATH}/settings').load(self.settings, settings_name)
        self.settings_name: str = settings_name
        pc = self.settings.setup.perception
        for runner in (pc.person_detector.runner, pc.pose_detector.runner, pc.person_segmenter.runner):
            runner.interval = 1             # every model on every set
            runner.offset = 0
        pc.person_segmenter.enabled = True
        self.settings.initialize()
        self.num_cams: int = self.settings.setup.num_cams
        max_players: int = self.settings.setup.max_players
        image_sizes: list[tuple[int, int]] = [frame_size(cam.sensor.resolution, SQUARE, cam.reprojection.frame_height)
                                              for cam in self.settings.setup.camera.cameras[:self.num_cams]]
        self.mask_size: tuple[int, int] = segmentation.crop_size(max(height for _, height in image_sizes))

        self.detector = person.PersonDetector(PersonDetectorModel.YOLO26N, pc.person_detector, self.num_cams)
        self.oc_sort: list[OcSortTracker] = [OcSortTracker(i) for i in range(self.num_cams)]
        self.player_selector = PlayerSelector(pc.player_selector, self.num_cams, max_players=CAM_PLAYERS)
        self.pose_detector = pose.PoseDetector(PoseDetectorModel.RTMPOSE_L, pc.pose_detector, max_players, self.num_cams)
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, pc.person_segmenter, max_players, self.mask_size, self.num_cams)
        pose_crop = Crop(pc.pose_detector, self.pose_detector.card.width, self.pose_detector.card.height, self.pose_detector)
        self.crops = CropStep(pose_crop, Crop(pc.person_segmenter, *self.segmenter.crop_size, self.segmenter), max_players=max_players)
        self.perception = Perception(max_players, self.crops, self.pose_detector, None, BoxPredictor(pc.box_predictor))
        self.upload = ImageUpload()
        self.stream = torch.cuda.Stream()
        self.models: dict[str, str] = {'person_detector': self.detector.card.name, 'pose_detector': self.pose_detector.card.name,
                                       'person_segmenter': self.segmenter.card.name}

        # The results of a set, as the stages hand them on, read once each model is settled
        self.camera_tracklets: list[CameraTracklets] = []
        self.player_messages: list[CameraTracklets] = []
        self.pose_sets: list[tuple[FrameDict | None, dict[int, float]]] = []
        self.mask_sets: list[Masks] = []

        # As main.py wires them, the threads aside
        for tracker in self.oc_sort:
            self.detector.add_detection_callback(tracker.submit_detection)
            tracker.add_tracklet_callback(self.camera_tracklets.append)
        self.player_selector.add_tracklet_callback(self.perception.set_tracklets)
        self.player_selector.add_cam_tracklets_callback(self.player_messages.append)
        self.crops.add_set_callback(self.pose_detector.submit)
        self.pose_detector.add_pose_set_callback(self.crops.set_last_poses)
        self.crops.add_set_callback(self.segmenter.submit, pc.person_segmenter)
        self.segmenter.add_segmentation_callback(self._on_masks)
        self.perception.add_pose_set_callback(lambda poses, timestamps: self.pose_sets.append((poses, timestamps)))

    def _on_masks(self, poses: FrameDict | None, masks: segmentation.ImageDict, timestamps: dict[int, float]) -> None:
        self.mask_sets.extend(Masks.by_camera(poses, masks, timestamps))

    def start(self) -> None:
        for model in (self.detector, self.pose_detector, self.segmenter):
            model.start()
        for model in (self.detector, self.pose_detector, self.segmenter):
            model.wait_ready()

    def stop(self) -> None:
        for model in (self.detector, self.pose_detector, self.segmenter):
            model.stop()

    @staticmethod
    def _settle(model: person.PersonDetector | pose.PoseDetector | segmentation.PersonSegmenter) -> None:
        deadline: float = time.perf_counter() + SETTLE_WAIT
        while not model.runner.settle():
            if time.perf_counter() > deadline:
                raise RuntimeError(f'{model.runner.name} did not settle in {SETTLE_WAIT:g} s')

    def run(self, folder: Path, frames_limit: int = 0) -> None:
        """The pass over the recording in `folder`; with `frames_limit`, its first sets only."""
        started: float = time.perf_counter()
        cams: list[int] = [cam_id for cam_id in range(self.num_cams) if ChunkFiles(folder, cam_id, CHUNK).headers.is_file()]
        if not cams:
            raise RuntimeError(f'{folder} holds no camera of this layout')
        if any((folder / f'{cam_id}_color_{CHUNK + 1:03d}.mp4').is_file() for cam_id in cams):
            raise RuntimeError(f'{folder} holds more than one chunk; the pass takes a recording of one')
        work: Path = folder / WORK
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        tracklet_codec = TrackletTrackCodec(players=True)
        pose_codec = PoseTrackCodec()
        captures = {cam_id: read_captures(ChunkFiles(folder, cam_id, CHUNK)) for cam_id in cams}
        fps: float = next(c.info.fps for c in captures.values() if c.info is not None)
        sizes: list[tuple[int, int]] = [(0, 0)] * self.num_cams
        for cam_id in cams:
            held = captures[cam_id].info
            assert held is not None
            color: dict[str, Any] = held.pictures[0].info
            sizes[cam_id] = int(color['width']), int(color['height'])
        masks_codec = segmentation.SegmentationMasksTrackCodec(CAM_PLAYERS, self.mask_size, sizes)
        codecs: list[TrackCodec] = [tracklet_codec, pose_codec, masks_codec]
        ours: list[TrackHeader] = [header for codec in codecs for header in codec.headers]
        mask_header: TrackHeader = masks_codec.headers[0]
        video = self.settings.setup.sequencer.session.video
        outputs: dict[int, CameraOutput] = {}
        for cam_id in cams:
            timestamps: list[float] = [line.timestamp for line in captures[cam_id].lines]
            assert mask_header.pixel_format is not None and mask_header.fidelity is not None
            writer = StreamWriter(mask_header.pixel_format, mask_header.fidelity, video.video_encoder, video.keyframe_interval,
                                  mask_header.quality, video.video_codec)
            writer.start(str(ChunkFiles(work, cam_id, CHUNK).picture(mask_header.name)), fps)
            outputs[cam_id] = CameraOutput(timestamps, {t: i for i, t in enumerate(timestamps)}, writer,
                                           np.zeros((self.mask_size[1], self.mask_size[0] * CAM_PLAYERS), np.uint8))
        readers: dict[int, cv2.VideoCapture] = {cam_id: cv2.VideoCapture(str(ChunkFiles(folder, cam_id, CHUNK).picture('color')))
                                                for cam_id in cams}
        index: int = 0
        try:
            for cam_frames in sets({cam_id: out.timestamps for cam_id, out in outputs.items()}, fps):
                if frames_limit and index >= frames_limit:
                    break
                images: dict[int, CameraFrame] = {}
                for cam_id, frame in cam_frames.items():
                    ok, image = readers[cam_id].read()
                    if not ok:
                        raise RuntimeError(f'camera {cam_id}\'s frame {frame} does not decode')
                    images[cam_id] = CameraFrame(cam_id, FrameType.VIDEO, image, outputs[cam_id].timestamps[frame], straightened=True)
                self._run_set(images)
                for result in self._results(tracklet_codec, pose_codec, masks_codec):
                    self._keep(result, outputs)
                for cam_id, frame in cam_frames.items():
                    outputs[cam_id].fill_to(frame + 1)      # a mask the set did not make
                index += 1
                if index % 1000 == 0:
                    logger.info('%s: %d sets, %.1f sets/s', folder.name, index, index / (time.perf_counter() - started))
        finally:
            for reader in readers.values():
                reader.release()
            for out in outputs.values():
                out.fill_to(len(out.timestamps))
                out.writer.stop()
        info: dict[str, Any] = {'made_by': 'apps/hd_trio/research/offline_perception.py', 'commit': commit(),
                                'settings_file': self.settings_name, 'models': self.models, 'every_frame': True,
                                'sets': index, 'frames_limit': frames_limit or None}
        self._write(folder, work, captures, outputs, ours, codecs, info)
        shutil.rmtree(work, ignore_errors=True)
        seconds: float = time.perf_counter() - started
        logger.info('%s: %d sets in %.0f s, %.1f sets/s, the recording %.0f s', folder.name, index, seconds, index / seconds,
                    max(out.timestamps[-1] for out in outputs.values()))

    def _run_set(self, images: dict[int, CameraFrame]) -> None:
        """One set through the stages: perception and the models it hands to, then the detector, the trackers and
        the player selector, whose players the next set is cut by."""
        uploaded: dict[int, torch.Tensor] = {}
        ready: torch.cuda.Event | None = None
        by_size: dict[tuple[int, ...], list[CameraFrame]] = {}
        for frame in images.values():
            by_size.setdefault(frame.image.shape, []).append(frame)
        for stack in by_size.values():
            tensors, ready = self.upload.upload(stack, self.stream)
            uploaded |= {frame.cam_id: tensor for frame, tensor in zip(stack, tensors)}
        assert ready is not None
        timestamps: dict[int, float] = {cam_id: frame.timestamp for cam_id, frame in images.items()}
        snapshot_images: dict[int, torch.Tensor | None] = dict(uploaded)
        self.perception._run((snapshot_images, timestamps, ready))
        self._settle(self.pose_detector)
        self._settle(self.segmenter)
        for cam_id, image in uploaded.items():
            self.detector.submit(GpuImage(cam_id, timestamps[cam_id], image, ready))
        self._settle(self.detector)
        torch.cuda.synchronize()        # the masks written before the codec reads them
        messages, self.camera_tracklets[:] = list(self.camera_tracklets), []
        for message in messages:
            self.player_selector._run([message, message.timestamp])

    def _results(self, tracklet_codec: TrackletTrackCodec, pose_codec: PoseTrackCodec,
                 masks_codec: segmentation.SegmentationMasksTrackCodec) -> list[tuple[int, float, dict[str, Any]]]:
        """The set's results through the codecs: (camera, capture, each track's picture or rows)."""
        items: list[tuple[TrackCodec, Any]] = [(pose_codec, item) for item in self.pose_sets]
        items += [(masks_codec, item) for item in self.mask_sets]
        items += [(tracklet_codec, item) for item in self.player_messages]
        self.pose_sets.clear()
        self.mask_sets.clear()
        self.player_messages.clear()
        return [(sample.cam_id, sample.timestamp, codec.encode(sample)) for codec, item in items for sample in codec.samples(item)]

    def _keep(self, result: tuple[int, float, dict[str, Any]], outputs: dict[int, CameraOutput]) -> None:
        cam_id, timestamp, tracks = result
        out: CameraOutput | None = outputs.get(cam_id)
        frame: int | None = out.frames.get(timestamp) if out is not None else None
        if out is None or frame is None:
            logger.warning('A result of camera %d at %.4f s matches no frame', cam_id, timestamp)
            return
        for name, value in tracks.items():
            if isinstance(value, list):
                out.rows.setdefault(name, {})[frame] = value
            else:
                out.add_picture(frame, value.image)

    def _write(self, folder: Path, work: Path, captures: dict[int, Captures], outputs: dict[int, CameraOutput],
               ours: list[TrackHeader], codecs: list[TrackCodec], info: dict[str, Any]) -> None:
        """Each camera's captures and headers anew, with the tracks it held and ours, and our files, moved into
        `folder`."""
        names: set[str] = {header.name for header in ours}
        for cam_id, out in outputs.items():
            held = captures[cam_id]
            assert held.info is not None
            kept: list[TrackHeader] = [header for header in held.info.headers if header.name not in names]
            kept_lines: dict[str, LineTrack] = {}
            for header in kept:
                if header.kind == TrackKind.LINE:
                    track: LineTrack | None = read_line_track(ChunkFiles(folder, cam_id, CHUNK), header)
                    if track is not None:
                        kept_lines[header.name] = track
            infos: dict[str, dict[str, Any]] = {header.name: header.info for header in kept}
            camera: Sample = Sample(cam_id, 0.0, None, (), None)        # what a codec's info reads of a sample
            for codec in codecs:
                fixed: dict[str, dict[str, Any]] = codec.info(camera)
                for header in codec.headers:
                    infos[header.name] = fixed.get(header.name, {}) | info
            writer = ChunkWriter(ChunkFiles(work, cam_id, CHUNK), held.info.fps, kept + ours, held.info.info)
            try:
                for line in held.lines:
                    rows: dict[str, list[Row]] = {name: track.rows(line.frame) for name, track in kept_lines.items()
                                                  if name in line.latencies}
                    latencies: dict[str, float | None] = dict(line.latencies)
                    for name, by_frame in out.rows.items():
                        if line.frame in by_frame:
                            rows[name] = by_frame[line.frame]
                            latencies[name] = None
                    if line.frame in out.pictures:
                        latencies[segmentation.SEGMENTATION_MASKS_TRACK] = None
                    writer.write(line.timestamp, rows, latencies, infos)
            finally:
                writer.close()
            if not finish_chunk(ChunkFiles(work, cam_id, CHUNK), folder):
                raise RuntimeError(f'camera {cam_id}\'s files not moved into {folder}')


def sets(timestamps: dict[int, list[float]], fps: float) -> list[dict[int, int]]:
    """The cameras' frames as sets of one moment, in capture order: each set the earliest frame waiting and every other
    camera's next frame within half a frame period of it, by camera: its frame number."""
    half: float = 0.5 / fps
    next_frame: dict[int, int] = {cam_id: 0 for cam_id in timestamps}
    found: list[dict[int, int]] = []
    while True:
        waiting = {cam_id: times[next_frame[cam_id]] for cam_id, times in timestamps.items() if next_frame[cam_id] < len(times)}
        if not waiting:
            return found
        first: float = min(waiting.values())
        moment: dict[int, int] = {cam_id: next_frame[cam_id] for cam_id, t in waiting.items() if t - first < half}
        for cam_id in moment:
            next_frame[cam_id] += 1
        found.append(moment)


def main() -> None:
    parser = ArgumentParser(description='hd_trio\'s PC perception over recordings, every frame')
    parser.add_argument('recordings', nargs='+', type=Path, help='a recording\'s folder, of one chunk per camera')
    parser.add_argument('--settings', default='umu', help='hd_trio\'s settings file')
    parser.add_argument('--frames', type=int, default=0, help='the sets to run; 0, all')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    for folder in args.recordings:
        offline = OfflinePass(args.settings)
        offline.start()
        try:
            offline.run(folder, args.frames)
        except Exception:
            logger.exception('%s not run', folder)
        finally:
            offline.stop()


if __name__ == '__main__':
    main()
