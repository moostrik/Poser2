"""What a recorded picture is, as its video stream's writer takes it and its reader hands it back (`PixelFormat`), how
closely it must come back (`Fidelity`), the encode that holds it on a chip, and the chip that encode runs on.
Design: VIDEO.md, Streams."""

import logging
from enum import IntEnum
from functools import cache

import numpy as np

from ..encoder import encode_works
from ..hardware import ClipCodec, Hardware, encoder_name

logger = logging.getLogger(__name__)


class PixelFormat(IntEnum):
    """A picture track's samples: 8-bit color, taken as BGR (H, W, 3), gray (H, W) or NV12 (H × 3/2, W) and read back
    as its reader is asked; 8-bit gray, (H, W) uint8; 12-bit gray, (H, W) uint16 codes 0 to 4095. A gray picture rides
    in the luma over a neutral chroma plane, so no range is converted on the way, and its stream is tagged full range,
    so a reader outside ours takes its codes as they are."""
    COLOR = 0
    GRAY = 1
    GRAY12 = 2


class Fidelity(IntEnum):
    """How closely a picture comes back: exact, bit for bit; lossy at the quality its producer gives; lossy at the
    recorder's codec and quality, for a picture that is only looked at."""
    EXACT = 0
    LOSSY = 1
    RECORDER = 2


NEUTRAL_UV: int = 128                   # the chroma of a gray picture, 8 bits
NEUTRAL_UV_12: int = 2048 << 4          # and of a 12-bit one, in p012's high bits
MAX_CODE_12: int = 4095


def gray_to_nv12(gray: np.ndarray) -> np.ndarray:
    """An (H, W) uint8 picture as one NV12 frame, (H × 3/2, W): the luma over a neutral chroma plane."""
    height, width = gray.shape
    frame: np.ndarray = np.empty((height * 3 // 2, width), np.uint8)
    frame[:height] = gray
    frame[height:] = NEUTRAL_UV
    return frame


def gray12_to_p012(codes: np.ndarray) -> np.ndarray:
    """(H, W) uint16 codes as one `p012le` frame, (H × 3/2, W) uint16: the codes in the luma's high 12 bits, over a
    neutral chroma plane; a code past 4095 is 4095."""
    height, width = codes.shape
    frame: np.ndarray = np.empty((height * 3 // 2, width), np.uint16)
    luma: np.ndarray = frame[:height]
    np.minimum(codes, MAX_CODE_12, out=luma)
    np.left_shift(luma, 4, out=luma)
    frame[height:] = NEUTRAL_UV_12
    return frame


def p012_to_gray12(raw: bytes | bytearray, width: int, height: int) -> np.ndarray:
    """One `p012le` frame's luma as (H, W) uint16 codes."""
    luma: np.ndarray = np.frombuffer(raw, np.uint16, width * height).reshape(height, width)
    return luma >> 4


def frame_bytes(pixel_format: PixelFormat, width: int, height: int, nv12: bool, color: bool) -> int:
    """The bytes of one decoded frame: a gray picture comes as NV12, a 12-bit one as `p012le`, color as NV12, BGR or
    gray."""
    if pixel_format == PixelFormat.GRAY12:
        return width * height * 3
    if pixel_format == PixelFormat.GRAY or nv12:
        return width * height * 3 // 2
    return width * height * (3 if color else 1)


def decode_pix_fmt(pixel_format: PixelFormat, nv12: bool, color: bool) -> str:
    """What the decoder hands a picture as: a gray one as NV12, a 12-bit one as `p012le`, color as asked (BGR matches
    getCvFrame)."""
    if pixel_format == PixelFormat.GRAY12:
        return 'p012le'
    if pixel_format == PixelFormat.GRAY or nv12:
        return 'nv12'
    return 'bgr24' if color else 'gray'


def picture_encode(pixel_format: PixelFormat, fidelity: Fidelity, hardware: Hardware, quality: int = 0,
                   codec: ClipCodec = ClipCodec.HEVC, keyframe_interval: int = 0) -> list[str]:
    """ffmpeg's output options for a picture track on `hardware` (not AUTO): exact, lossless, on the GPU or the CPU;
    lossy at the producer's `quality` in the recorder's `codec`; at the recorder's `codec` and `quality` (0: the
    encoder's default). A 12-bit picture is HEVC, on the iGPU or the CPU, and HEVC is tagged `hvc1`. A gray
    picture's stream is tagged full range, as its codes are. No picture has B-frames: its frames are stored in their
    order. A keyframe every `keyframe_interval` frames exactly (0: as the encoder likes). Raises ValueError where `hardware` has no encoder that holds the picture."""
    twelve: bool = pixel_format == PixelFormat.GRAY12
    pix_fmt: str = 'p012le' if twelve else 'nv12' if pixel_format == PixelFormat.GRAY else 'yuv420p'
    if twelve and hardware == Hardware.GPU:
        raise ValueError(f'{hardware.value} has no 12-bit encoder: a 12-bit picture is recorded on the iGPU or the CPU')
    if twelve and hardware == Hardware.CPU:
        pix_fmt = 'yuv420p12le'
    if fidelity == Fidelity.EXACT:
        if hardware == Hardware.GPU:
            args: list[str] = ['-c:v', encoder_name(ClipCodec.HEVC, hardware), '-tune', 'lossless']
        elif hardware == Hardware.CPU:
            args = ['-c:v', encoder_name(ClipCodec.HEVC, hardware), '-x265-params', 'lossless=1']
        else:
            raise ValueError(f'{hardware.value} has no lossless encoder: an exact picture is recorded on the GPU or the CPU')
    else:
        quality_option: str = '-crf' if hardware == Hardware.CPU else '-q:v'     # libx264 and libx265 ignore -q:v
        args = ['-c:v', encoder_name(ClipCodec.HEVC if twelve else codec, hardware)] + ([quality_option, str(quality)] if quality > 0 else [])
    args += ['-pix_fmt', pix_fmt]
    hevc: bool = args[1].startswith('hevc') or args[1] == 'libx265'
    if pixel_format != PixelFormat.COLOR:     # its codes span the full range: tagged so in the stream, no pixel changed
        args += ['-bsf:v', f'{"hevc" if hevc else "h264"}_metadata=video_full_range_flag=1']
    if hevc:
        args += ['-tag:v', 'hvc1']          # an HEVC `.mp4` as Apple's players take it
    args += ['-bf', '0']
    if keyframe_interval > 0:
        args += ['-g', str(keyframe_interval), '-keyint_min', str(keyframe_interval)]     # no early keyframes
    return args


def picture_encoder_works(pixel_format: PixelFormat, fidelity: Fidelity, hardware: Hardware, quality: int = 0,
                          codec: ClipCodec = ClipCodec.HEVC) -> bool:
    """A one-frame trial of the encode that holds the picture on `hardware` (`picture_encode`), its codec and pixel
    format; True when it passes. Raises ValueError where `hardware` has no encoder that holds the picture."""
    encode: list[str] = picture_encode(pixel_format, fidelity, hardware, quality, codec)
    return encode_works(encode, f'{hardware.value} {pixel_format.name.lower()} {encode[1]}')


@cache
def picture_hardware(pixel_format: PixelFormat, fidelity: Fidelity, hardware: Hardware, quality: int = 0,
                     codec: ClipCodec = ClipCodec.HEVC) -> Hardware:
    """The chip the picture is encoded on: `hardware` when its trial passes, else the CPU, logged once. Raises
    ValueError where `hardware` has no encoder that holds the picture."""
    if hardware == Hardware.CPU or picture_encoder_works(pixel_format, fidelity, hardware, quality, codec):
        return hardware
    logger.warning('%s refuses a %s picture: it is encoded on the CPU', hardware.value, pixel_format.name.lower())
    return Hardware.CPU
