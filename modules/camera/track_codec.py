"""The camera's tracks in a recording: its color, its readings and, where it delivers depth, its depth and the depth's
confidence (`CameraTrackCodec`), its tracklets with the players it holds (`TrackletTrackCodec`), and the player masks
a camera pipeline makes (`MasksTrackCodec`); each the producer's round trip of its items (`recording.TrackCodec`). The
depth rides as 12-bit codes, millimeters in `DEPTH_STEP_MM` steps (`depth_codes`, `codes_depth`); a mask's slots as
gray levels spread over the range (`slot_levels`, `level_slots`). A recording's fixed info of the camera is
`CameraTrackInfo`."""

import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from modules.recording import Capture, CaptureRole, LineSample, Picture, Sample, TrackHeader, line_header, number, \
    picture_header, read_number
from modules.utils import Rect
from modules.video import Fidelity, PixelFormat

from .frame import CameraFrame, DepthAlignment, FrameReadings, FrameType
from .tracklet import NO_SLOT, CameraMasks, CameraTracklet, CameraTracklets, TrackingStatus, Tracklet, TrackletDict

COLOR_TRACK: str = 'color'
READINGS_TRACK: str = 'readings'
DEPTH_TRACK: str = 'depth'
CONFIDENCE_TRACK: str = 'confidence'
TRACKLETS_TRACK: str = 'tracklets'
PLAYERS_TRACK: str = 'players'
MASKS_TRACK: str = 'masks'
MASK_SLOTS_TRACK: str = 'mask_slots'

DEPTH_STEP_MM: int = 3          # a depth code's millimeters
DEPTH_QUALITY: int = 10         # the depth's constant quality, `-q:v`
NO_DEPTH_MM: int = 100          # the codec leaves up to 12 mm where there was none; nothing real is this close
MAX_DEPTH_CODE: int = 4095      # 12 bits


def depth_codes(depth: np.ndarray, step_mm: int = DEPTH_STEP_MM) -> np.ndarray:
    """uint16 millimeters (H, W) as 12-bit codes of `step_mm`."""
    return np.minimum(depth // step_mm, MAX_DEPTH_CODE).astype(np.uint16)


def codes_depth(codes: np.ndarray, step_mm: int = DEPTH_STEP_MM) -> np.ndarray:
    """12-bit codes of `step_mm` as uint16 millimeters (H, W), 0 where there is no depth."""
    depth: np.ndarray = codes.astype(np.uint16) * np.uint16(step_mm)
    depth[depth < NO_DEPTH_MM] = 0
    return depth


def slot_levels(image: np.ndarray, slots: int) -> np.ndarray:
    """A mask of slots (uint8, `NO_SLOT` none) as gray levels: none 0, slot s at (s + 1) × 255 / `slots`, so the
    `slots` players are as far apart as the range allows and come back from lossy coding (`level_slots`). A slot
    beyond `slots` is none."""
    table: np.ndarray = np.zeros(256, dtype=np.uint8)
    table[:slots] = np.round(np.arange(1, slots + 1) * 255.0 / slots).astype(np.uint8)
    return table[image]


def level_slots(levels: np.ndarray, slots: int) -> np.ndarray:
    """Gray levels as `slot_levels` makes them, after lossy coding, back to a mask of slots: each to its nearest level."""
    nearest: np.ndarray = np.round(np.arange(256) * slots / 255.0).astype(np.int16)
    table: np.ndarray = np.where(nearest > 0, nearest - 1, NO_SLOT).astype(np.uint8)
    return table[levels]


@dataclass(frozen=True)
class CameraTrackInfo:
    """What a recording keeps of the camera's tracks once a chunk: whether it straightened its frames itself, their
    size and 3x3 lens in px, whether they are still to be mirrored left to right (each None, or False for the
    mirror, where not recorded), and whether depth was recorded with them, with its alignment (None: on the video's
    view already) and its codes' step."""
    straightened: bool | None
    size: tuple[int, int] | None
    intrinsics: list[list[float]] | None
    mirror: bool
    depth: bool
    alignment: DepthAlignment | None
    step_mm: int

    @staticmethod
    def of(headers: dict[str, TrackHeader]) -> 'CameraTrackInfo':
        """The info in a capture's headers; a clip of before keeps none."""
        color: dict[str, Any] = headers[COLOR_TRACK].info if COLOR_TRACK in headers else {}
        depth: dict[str, Any] | None = headers[DEPTH_TRACK].info if DEPTH_TRACK in headers else None
        alignment: dict[str, Any] | None = depth.get('alignment') if depth is not None else None
        size: tuple[int, int] | None = (int(color['width']), int(color['height'])) if 'width' in color else None
        straightened: Any = color.get('straightened')
        return CameraTrackInfo(bool(straightened) if straightened is not None else None, size, color.get('intrinsics'),
                               bool(color.get('mirror', False)), depth is not None,
                               DepthAlignment(**{**alignment, 'color_size': tuple(alignment['color_size'])}) if alignment else None,
                               int(depth.get('step', DEPTH_STEP_MM)) if depth is not None else DEPTH_STEP_MM)


def line_readings(sample: LineSample | None) -> FrameReadings | None:
    """The readings of a sample of the `readings` track; None where none came."""
    value: Any = sample.value.get('readings') if sample is not None and isinstance(sample.value, dict) else None
    if value is None:
        return None
    return FrameReadings(read_number(value['tilt']), read_number(value['roll']), int(value['exposure']), int(value['iso']))


def recorded_readings(capture: Capture) -> FrameReadings | None:
    """A capture's recorded readings; None where none came."""
    return line_readings(capture.lines.get(READINGS_TRACK))


class CameraTrackCodec:
    """A camera's frames as tracks: the color, a picture the recorder's codec keeps, and its readings, a line, both
    from one color frame; with `depth` the depth, 12-bit codes kept lossy, and its confidence, gray, both from one depth
    frame. Each completes the capture. A depth frame without a confidence fails its encode, which drops the capture."""

    def __init__(self, depth: bool) -> None:
        self._headers: list[TrackHeader] = [picture_header(COLOR_TRACK, CaptureRole.COMPLETES, PixelFormat.COLOR, Fidelity.RECORDER),
                                            line_header(READINGS_TRACK, CaptureRole.COMPLETES)]
        if depth:
            self._headers += [picture_header(DEPTH_TRACK, CaptureRole.COMPLETES, PixelFormat.GRAY12, Fidelity.LOSSY, DEPTH_QUALITY),
                              picture_header(CONFIDENCE_TRACK, CaptureRole.COMPLETES, PixelFormat.GRAY, Fidelity.LOSSY)]
        self.depth: bool = depth

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [(COLOR_TRACK, READINGS_TRACK)] + ([(DEPTH_TRACK, CONFIDENCE_TRACK)] if self.depth else [])

    def samples(self, item: CameraFrame) -> list[Sample]:
        if item.kind == FrameType.VIDEO:
            return [Sample(item.cam_id, item.timestamp, item.arrival, (COLOR_TRACK, READINGS_TRACK), item, item.image.nbytes)]
        if not self.depth:
            return []
        nbytes: int = item.image.nbytes + (item.confidence.nbytes if item.confidence is not None else 0)
        return [Sample(item.cam_id, item.timestamp, item.arrival, (DEPTH_TRACK, CONFIDENCE_TRACK), item, nbytes)]

    def encode(self, sample: Sample) -> dict[str, Picture | Any]:
        frame: CameraFrame = sample.item
        if frame.kind == FrameType.VIDEO:
            readings: FrameReadings | None = frame.readings
            source = frame.source_frame
            return {COLOR_TRACK: Picture(frame.image, frame.nv12),
                    READINGS_TRACK: {'readings': {'tilt': number(readings.tilt), 'roll': number(readings.roll),
                                            'exposure': readings.exposure, 'iso': readings.iso} if readings is not None else None,
                               'source_frame': asdict(source) if source is not None else None}}
        if frame.confidence is None:
            raise ValueError(f"camera {frame.cam_id}'s depth came without a confidence")
        return {DEPTH_TRACK: Picture(depth_codes(frame.image)), CONFIDENCE_TRACK: Picture(frame.confidence)}

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]:
        frame: CameraFrame = sample.item
        if frame.kind == FrameType.VIDEO:
            height: int = frame.image.shape[0] * 2 // 3 if frame.nv12 else frame.image.shape[0]
            return {COLOR_TRACK: {'width': frame.image.shape[1], 'height': height, 'intrinsics': frame.intrinsics,
                            'mirror': frame.mirror, 'straightened': frame.straightened}}
        return {DEPTH_TRACK: {'alignment': asdict(frame.alignment) if frame.alignment is not None else None, 'step': DEPTH_STEP_MM}}

    def decode(self, capture: Capture) -> list[CameraFrame]:
        """A capture's frames as the camera delivered them, without the reprojection a camera that did not straighten
        them adds: the color, stamped with the capture, and with depth in it its depth in millimeters with its
        confidence. The color is packed NV12 where the player decoded it so. A clip of before plays straight."""
        info: CameraTrackInfo = CameraTrackInfo.of(capture.headers)
        straight: bool = info.straightened is not False
        frames: list[CameraFrame] = []
        color: Picture | None = capture.pictures.get(COLOR_TRACK)
        if color is not None:
            frames.append(CameraFrame(capture.cam_id, FrameType.VIDEO, color.image, capture.timestamp, nv12=color.nv12,
                                      mirror=info.mirror, readings=recorded_readings(capture), intrinsics=info.intrinsics,
                                      straightened=straight))
        codes: Picture | None = capture.pictures.get(DEPTH_TRACK)
        if codes is not None:
            confidence: Picture | None = capture.pictures.get(CONFIDENCE_TRACK)
            frames.append(CameraFrame(capture.cam_id, FrameType.DEPTH, codes_depth(codes.image, info.step_mm), capture.timestamp,
                                      mirror=info.mirror, intrinsics=info.intrinsics, alignment=info.alignment,
                                      confidence=confidence.image if confidence is not None else None, straightened=False))
        return frames


def _tracklet_value(tracklet: CameraTracklet) -> dict[str, Any]:
    return {'id': tracklet.id, 'status': tracklet.status.name, 'roi': [number(v) for v in tracklet.roi], 'age': tracklet.age,
            'track_id': tracklet.track_id}


def _player_value(player: Tracklet[None]) -> dict[str, Any]:
    return {'track_id': player.track_id, 'status': player.status.name, 'roi': [number(v) for v in player.roi],
            'timestamp': player.timestamp, 'created_at': player.created_at, 'last_active': player.last_active,
            'device_id': player.device_id, 'device_age': player.device_age}


def _rect(values: list) -> Rect:
    return Rect(*(read_number(v) for v in values))


class TrackletTrackCodec:
    """A camera's tracklets in the straight image as a line that follows the capture, with `players` the players a
    camera that picks them holds as another, both from one tracklets message. Tracklets not straightened are an
    error."""

    def __init__(self, players: bool) -> None:
        self._headers: list[TrackHeader] = [line_header(TRACKLETS_TRACK, CaptureRole.FOLLOWS)]
        if players:
            self._headers.append(line_header(PLAYERS_TRACK, CaptureRole.FOLLOWS))
        self._tracks: tuple[str, ...] = tuple(header.name for header in self._headers)

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [self._tracks]

    def samples(self, item: CameraTracklets) -> list[Sample]:
        if not item.straightened:
            raise ValueError(f'camera {item.cam_id}: a recording takes straightened tracklets only')
        return [Sample(item.cam_id, item.timestamp, item.arrival, self._tracks, item)]

    def encode(self, sample: Sample) -> dict[str, Any]:
        message: CameraTracklets = sample.item
        values: dict[str, Any] = {TRACKLETS_TRACK: [_tracklet_value(t) for t in message.tracklets]}
        if PLAYERS_TRACK in self._tracks:
            values[PLAYERS_TRACK] = ({str(slot): _player_value(p) for slot, p in message.players.items()}
                               if message.players is not None else None)
        return values

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]:
        return {}

    def decode(self, capture: Capture) -> list[CameraTracklets]:
        """The capture's tracklets, stamped with the capture, and the players with their times moved onto the play's
        clock as the capture's; none where none came."""
        sample: LineSample | None = capture.lines.get(TRACKLETS_TRACK)
        if sample is None:
            return []
        cam_id, timestamp = capture.cam_id, capture.timestamp
        tracklets: list[CameraTracklet] = [
            CameraTracklet(cam_id=cam_id, id=t['id'], status=TrackingStatus[t['status']], roi=_rect(t['roi']), age=t['age'],
                           timestamp=timestamp, track_id=t.get('track_id')) for t in sample.value]
        players: TrackletDict[None] | None = None
        recorded: LineSample | None = capture.lines.get(PLAYERS_TRACK) if PLAYERS_TRACK in self._tracks else None
        if recorded is not None and recorded.value is not None:
            shift: float = timestamp - recorded.timestamp
            players = {int(slot): Tracklet(cam_id, p['track_id'], timestamp=p['timestamp'] + shift,
                                           created_at=p['created_at'] + shift, last_active=p['last_active'] + shift,
                                           status=TrackingStatus[p['status']], roi=_rect(p['roi']), device_id=p['device_id'],
                                           device_age=p['device_age']) for slot, p in recorded.value.items()}
        return [CameraTracklets(cam_id, timestamp, tracklets, straightened=True, players=players)]


class MasksTrackCodec:
    """A camera pipeline's player masks in the straight image as two tracks that follow the capture, both from one
    masks message: the mask, a gray picture kept lossy, its slots as levels for `slots` players (`slot_levels`, the
    count in its info); and a line of the slots found and whether the frame had a mask. A message without a mask fills
    no picture: the recorder's empty one stands in, and the line says there is none. Masks not straightened are an
    error."""

    def __init__(self, slots: int) -> None:
        self.slots: int = slots
        self._headers: list[TrackHeader] = [picture_header(MASKS_TRACK, CaptureRole.FOLLOWS, PixelFormat.GRAY, Fidelity.LOSSY),
                                            line_header(MASK_SLOTS_TRACK, CaptureRole.FOLLOWS)]

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [(MASKS_TRACK, MASK_SLOTS_TRACK)]

    def samples(self, item: CameraMasks) -> list[Sample]:
        if not item.straightened:
            raise ValueError(f'camera {item.cam_id}: a recording takes straightened masks only')
        nbytes: int = item.image.nbytes if item.image is not None else 0
        return [Sample(item.cam_id, item.timestamp, time.perf_counter(), (MASKS_TRACK, MASK_SLOTS_TRACK), item, nbytes)]

    def encode(self, sample: Sample) -> dict[str, Picture | Any]:
        masks: CameraMasks = sample.item
        values: dict[str, Picture | Any] = {MASK_SLOTS_TRACK: {'slots': sorted(masks.slots), 'mask': masks.image is not None}}
        if masks.image is not None:
            values[MASKS_TRACK] = Picture(slot_levels(masks.image, self.slots))
        return values

    def info(self, sample: Sample) -> dict[str, dict[str, Any]]:
        return {MASKS_TRACK: {'slots': self.slots}}

    def decode(self, capture: Capture) -> list[CameraMasks]:
        """The capture's masks, stamped with the capture, the levels back to slots by the count recorded; none where
        none came."""
        sample: LineSample | None = capture.lines.get(MASK_SLOTS_TRACK)
        if sample is None:
            return []
        picture: Picture | None = capture.pictures.get(MASKS_TRACK) if sample.value['mask'] else None
        levels: np.ndarray | None = picture.image if picture is not None else None
        header: TrackHeader | None = capture.headers.get(MASKS_TRACK)
        slots: int = int(header.info.get('slots', self.slots)) if header is not None else self.slots
        image: np.ndarray | None = level_slots(levels, slots) if levels is not None else None
        return [CameraMasks(capture.cam_id, capture.timestamp, image, frozenset(int(s) for s in sample.value['slots']),
                            straightened=True)]
