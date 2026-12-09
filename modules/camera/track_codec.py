"""The camera's tracks in a recording: its color, its IMU's and its sensor's readings, in a fed run the recorded frame
each frame was, and, where it delivers depth, its depth and the depth's confidence (`CameraTrackCodec`), its tracklets
with the players it holds (`TrackletTrackCodec`), and the player masks a camera pipeline makes (`MasksTrackCodec`);
each the producer's round trip of its items (`recording.TrackCodec`). The depth rides as 12-bit codes, millimeters in
`DEPTH_STEP_MM` steps (`depth_codes`, `codes_depth`); a mask's slots as gray levels spread over the range
(`slot_levels`, `level_slots`). The line tracks' rows are made by `imu_row`, `sensor_row`, `source_row`,
`tracklet_row`, `player_row` and `mask_slot_row`, in their columns. A recording's fixed info of the camera is
`CameraTrackInfo`."""

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from modules.recording import Capture, CaptureRole, LineSample, Picture, Row, Sample, SourceFrame, TrackHeader, line_header, \
    picture_header, read_float, read_int, read_optional_int
from modules.utils import Rect
from modules.video import Fidelity, PixelFormat

from .frame import CameraFrame, DepthAlignment, FrameType, ImuReading, SensorReading
from .tracklet import NO_SLOT, CameraMasks, CameraTracklet, CameraTracklets, TrackingStatus, Tracklet, TrackletDict

COLOR_TRACK: str = 'color'
IMU_TRACK: str = 'imu'
SENSOR_TRACK: str = 'sensor'
SOURCE_TRACK: str = 'source'
DEPTH_TRACK: str = 'depth'
CONFIDENCE_TRACK: str = 'confidence'
TRACKLETS_TRACK: str = 'tracklets'
PLAYERS_TRACK: str = 'players'
MASKS_TRACK: str = 'masks'
MASK_SLOTS_TRACK: str = 'mask_slots'

DEPTH_STEP_MM: int = 3          # a depth code's millimeters
NO_DEPTH_MM: int = 100          # the codec leaves up to 12 mm where there was none; nothing real is this close
MAX_DEPTH_CODE: int = 4095      # 12 bits

IMU_COLUMNS: tuple[str, ...] = ('tilt', 'roll')
SENSOR_COLUMNS: tuple[str, ...] = ('exposure', 'iso')
SOURCE_COLUMNS: tuple[str, ...] = ('chunk', 'number')
BOX_COLUMNS: tuple[str, ...] = ('box_x', 'box_y', 'box_width', 'box_height')
TRACKLET_COLUMNS: tuple[str, ...] = ('id', 'status', *BOX_COLUMNS, 'age', 'track_id')
PLAYER_COLUMNS: tuple[str, ...] = ('slot', 'track_id', 'status', *BOX_COLUMNS, 'player_timestamp', 'created_at', 'last_active',
                                   'device_id', 'device_age')
MASK_SLOT_COLUMNS: tuple[str, ...] = ('slot',)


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


def imu_row(imu: ImuReading | None) -> Row:
    """A color frame's row of the `imu` track: tilt and roll (°); empty cells where the IMU reported nothing."""
    return {'tilt': imu.tilt, 'roll': imu.roll} if imu is not None else {}


def sensor_row(sensor: SensorReading | None) -> Row:
    """A color frame's row of the `sensor` track: exposure (µs) and ISO; empty cells where the sensor reported
    nothing."""
    return {'exposure': sensor.exposure, 'iso': sensor.iso} if sensor is not None else {}


def source_row(source: SourceFrame) -> Row:
    """A fed color frame's row of the `source` track: the recorded frame it was, its chunk and its number."""
    return {'chunk': source.chunk, 'number': source.number}


def line_imu(sample: LineSample | None) -> ImuReading | None:
    """The IMU's reading in a sample of the `imu` track; None where none came or its cells are empty."""
    row: Row | None = sample.rows[0] if sample is not None and sample.rows else None
    if row is None or (row.get('tilt') in ('', None) and row.get('roll') in ('', None)):
        return None
    return ImuReading(read_float(row['tilt']), read_float(row['roll']))


def line_sensor(sample: LineSample | None) -> SensorReading | None:
    """The sensor's reading in a sample of the `sensor` track; None where none came or its cells are empty."""
    row: Row | None = sample.rows[0] if sample is not None and sample.rows else None
    if row is None or read_optional_int(row.get('exposure')) is None:
        return None
    return SensorReading(read_int(row['exposure']), read_int(row['iso']))


def recorded_imu(capture: Capture) -> ImuReading | None:
    """A capture's recorded IMU reading; None where none came."""
    return line_imu(capture.lines.get(IMU_TRACK))


def recorded_sensor(capture: Capture) -> SensorReading | None:
    """A capture's recorded sensor reading; None where none came."""
    return line_sensor(capture.lines.get(SENSOR_TRACK))


class CameraTrackCodec:
    """A camera's frames as tracks: the color, a picture the recorder's codec keeps, and its IMU's and its sensor's
    readings, a line each, all from one color frame, with `source` (a fed run) the recorded frame it was, a line
    without a row for a frame not fed; with `depth` the depth, 12-bit codes kept lossy, and its confidence, gray, both
    from one depth frame. Each completes the capture. A depth frame without a confidence fails its encode, which drops
    the capture."""

    def __init__(self, depth: bool, source: bool = False) -> None:
        self._color_tracks: tuple[str, ...] = (COLOR_TRACK, IMU_TRACK, SENSOR_TRACK) + ((SOURCE_TRACK,) if source else ())
        self._headers: list[TrackHeader] = [picture_header(COLOR_TRACK, CaptureRole.COMPLETES, PixelFormat.COLOR, Fidelity.RECORDER),
                                            line_header(IMU_TRACK, CaptureRole.COMPLETES, IMU_COLUMNS),
                                            line_header(SENSOR_TRACK, CaptureRole.COMPLETES, SENSOR_COLUMNS)]
        if source:
            self._headers.append(line_header(SOURCE_TRACK, CaptureRole.COMPLETES, SOURCE_COLUMNS))
        if depth:
            self._headers += [picture_header(DEPTH_TRACK, CaptureRole.COMPLETES, PixelFormat.GRAY12, Fidelity.LOSSY),
                              picture_header(CONFIDENCE_TRACK, CaptureRole.COMPLETES, PixelFormat.GRAY, Fidelity.LOSSY)]
        self.depth: bool = depth
        self.source: bool = source

    @property
    def headers(self) -> list[TrackHeader]:
        return self._headers

    @property
    def item_tracks(self) -> list[tuple[str, ...]]:
        return [self._color_tracks] + ([(DEPTH_TRACK, CONFIDENCE_TRACK)] if self.depth else [])

    def samples(self, item: CameraFrame) -> list[Sample]:
        if item.kind == FrameType.VIDEO:
            return [Sample(item.cam_id, item.timestamp, item.arrival, self._color_tracks, item, item.image.nbytes)]
        if not self.depth:
            return []
        nbytes: int = item.image.nbytes + (item.confidence.nbytes if item.confidence is not None else 0)
        return [Sample(item.cam_id, item.timestamp, item.arrival, (DEPTH_TRACK, CONFIDENCE_TRACK), item, nbytes)]

    def encode(self, sample: Sample) -> dict[str, Picture | list[Row]]:
        frame: CameraFrame = sample.item
        if frame.kind == FrameType.VIDEO:
            values: dict[str, Picture | list[Row]] = {COLOR_TRACK: Picture(frame.image, frame.nv12),
                                                      IMU_TRACK: [imu_row(frame.imu)], SENSOR_TRACK: [sensor_row(frame.sensor)]}
            if self.source:
                values[SOURCE_TRACK] = [source_row(frame.source_frame)] if frame.source_frame is not None else []
            return values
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
                                      mirror=info.mirror, imu=recorded_imu(capture), sensor=recorded_sensor(capture),
                                      intrinsics=info.intrinsics,
                                      straightened=straight))
        codes: Picture | None = capture.pictures.get(DEPTH_TRACK)
        if codes is not None:
            confidence: Picture | None = capture.pictures.get(CONFIDENCE_TRACK)
            frames.append(CameraFrame(capture.cam_id, FrameType.DEPTH, codes_depth(codes.image, info.step_mm), capture.timestamp,
                                      mirror=info.mirror, intrinsics=info.intrinsics, alignment=info.alignment,
                                      confidence=confidence.image if confidence is not None else None, straightened=False))
        return frames


def _box(rect: Rect) -> Row:
    return dict(zip(BOX_COLUMNS, (rect.x, rect.y, rect.width, rect.height)))


def _rect(row: Row) -> Rect:
    return Rect(*(read_float(row[column]) for column in BOX_COLUMNS))


def tracklet_row(tracklet: CameraTracklet) -> Row:
    """A tracklet's row of the `tracklets` track; its `track_id` is the slot, empty while not on one."""
    return {'id': tracklet.id, 'status': tracklet.status.name, **_box(tracklet.roi), 'age': tracklet.age, 'track_id': tracklet.track_id}


def player_row(slot: int, player: Tracklet[None]) -> Row:
    """A player's row of the `players` track, by its slot; `player_timestamp` is the player's own time."""
    return {'slot': slot, 'track_id': player.track_id, 'status': player.status.name, **_box(player.roi),
            'player_timestamp': player.timestamp, 'created_at': player.created_at, 'last_active': player.last_active,
            'device_id': player.device_id, 'device_age': player.device_age}


def mask_slot_row(slot: int) -> Row:
    """A slot's row of the `mask_slots` track: a player found in the frame."""
    return {'slot': slot}


class TrackletTrackCodec:
    """A camera's tracklets in the straight image as a line that follows the capture, with `players` the players a
    camera that picks them holds as another, both from one tracklets message. Tracklets not straightened are an
    error."""

    def __init__(self, players: bool) -> None:
        self._headers: list[TrackHeader] = [line_header(TRACKLETS_TRACK, CaptureRole.FOLLOWS, TRACKLET_COLUMNS)]
        if players:
            self._headers.append(line_header(PLAYERS_TRACK, CaptureRole.FOLLOWS, PLAYER_COLUMNS))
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

    def encode(self, sample: Sample) -> dict[str, Picture | list[Row]]:
        """The tracklets' rows, and the players' where the message holds players: a message of a camera that picks
        nobody does not run the players track."""
        message: CameraTracklets = sample.item
        values: dict[str, Picture | list[Row]] = {TRACKLETS_TRACK: [tracklet_row(t) for t in message.tracklets]}
        if PLAYERS_TRACK in self._tracks and message.players is not None:
            values[PLAYERS_TRACK] = [player_row(slot, p) for slot, p in sorted(message.players.items())]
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
            CameraTracklet(cam_id=cam_id, id=read_int(t['id']), status=TrackingStatus[t['status']], roi=_rect(t),
                           age=read_int(t['age']), timestamp=timestamp, track_id=read_optional_int(t['track_id']))
            for t in sample.rows]
        players: TrackletDict[None] | None = None
        recorded: LineSample | None = capture.lines.get(PLAYERS_TRACK) if PLAYERS_TRACK in self._tracks else None
        if recorded is not None:
            shift: float = timestamp - recorded.timestamp
            players = {read_int(p['slot']): Tracklet(cam_id, read_optional_int(p['track_id']),
                                                      timestamp=read_float(p['player_timestamp']) + shift,
                                                      created_at=read_float(p['created_at']) + shift,
                                                      last_active=read_float(p['last_active']) + shift,
                                                      status=TrackingStatus[p['status']], roi=_rect(p),
                                                      device_id=read_int(p['device_id']), device_age=read_int(p['device_age']))
                       for p in recorded.rows}
        return [CameraTracklets(cam_id, timestamp, tracklets, straightened=True, players=players)]


class MasksTrackCodec:
    """A camera pipeline's player masks in the straight image as two tracks that follow the capture, both from one
    masks message: the mask, a gray picture kept lossy, its slots as levels for `slots` players (`slot_levels`, the
    count in its info); and a line of the slots found, a row each. A message without a mask fills no picture: the
    recorder's empty one stands in, recorded as never come. Masks not straightened are an
    error."""

    def __init__(self, slots: int) -> None:
        self.slots: int = slots
        self._headers: list[TrackHeader] = [picture_header(MASKS_TRACK, CaptureRole.FOLLOWS, PixelFormat.GRAY, Fidelity.LOSSY),
                                            line_header(MASK_SLOTS_TRACK, CaptureRole.FOLLOWS, MASK_SLOT_COLUMNS)]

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

    def encode(self, sample: Sample) -> dict[str, Picture | list[Row]]:
        masks: CameraMasks = sample.item
        values: dict[str, Picture | list[Row]] = {MASK_SLOTS_TRACK: [mask_slot_row(slot) for slot in sorted(masks.slots)]}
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
        picture: Picture | None = capture.pictures.get(MASKS_TRACK)
        levels: np.ndarray | None = picture.image if picture is not None else None
        header: TrackHeader | None = capture.headers.get(MASKS_TRACK)
        slots: int = int(header.info.get('slots', self.slots)) if header is not None else self.slots
        image: np.ndarray | None = level_slots(levels, slots) if levels is not None else None
        return [CameraMasks(capture.cam_id, capture.timestamp, image, frozenset(read_int(row['slot']) for row in sample.rows),
                            straightened=True)]
