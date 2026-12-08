"""The chips video is encoded and decoded on, the codecs, and what ffmpeg calls an encoder or a hardware decode on each."""

import logging
from enum import Enum

from .process import run

logger = logging.getLogger(__name__)


class Hardware(Enum):
    """The chip a clip is encoded or decoded on. AUTO, to encode: the first whose trial passes, the iGPU, the GPU, the
    CPU."""
    AUTO = 'Auto'
    CPU  = 'CPU'
    iGPU = 'Intel iGPU'
    GPU  = 'Nvidia GPU'


class ClipCodec(Enum):
    H264 = 'h264'
    HEVC = 'hevc'


ENCODER_NAMES: dict[tuple[ClipCodec, Hardware], str] = {
    (ClipCodec.H264, Hardware.CPU):  'libx264',
    (ClipCodec.H264, Hardware.iGPU): 'h264_qsv',
    (ClipCodec.H264, Hardware.GPU):  'h264_nvenc',
    (ClipCodec.HEVC, Hardware.CPU):  'libx265',
    (ClipCodec.HEVC, Hardware.iGPU): 'hevc_qsv',
    (ClipCodec.HEVC, Hardware.GPU):  'hevc_nvenc',
}

DECODE_API: str = 'd3d12va'     # on the iGPU 25 % faster than d3d11va for a recording's chunk
DECODE_ADAPTERS: dict[Hardware, int] = {Hardware.GPU: 0, Hardware.iGPU: 1}     # DXGI adapter indices on the rig


def encoder_name(codec: ClipCodec, hardware: Hardware) -> str:
    """What ffmpeg calls `codec`'s encoder on `hardware` (not AUTO)."""
    return ENCODER_NAMES[(codec, hardware)]


DOWNLOAD_FILTER: str = 'hwdownload,format=nv12'     # an 8-bit frame on the chip copied to memory


def hwaccel_args(hardware: Hardware, on_chip: bool = False) -> list[str]:
    """ffmpeg's input options for a hardware decode on `hardware`; none for the CPU (and AUTO), which decodes in
    software. `on_chip`: the frames stay on the chip, for `DOWNLOAD_FILTER` to copy to memory, which ffmpeg's own copy
    does slower; a decode that falls back to software then fails instead of going on without a word."""
    adapter = DECODE_ADAPTERS.get(hardware)
    if adapter is None:
        return []
    if on_chip:
        return ['-init_hw_device', f'{DECODE_API}=chip:{adapter}', '-hwaccel', DECODE_API, '-hwaccel_device', 'chip',
                '-hwaccel_output_format', 'd3d12']
    return ['-hwaccel', DECODE_API, '-hwaccel_device', str(adapter)]


def decoder_works(hardware: Hardware, path: str) -> bool:
    """A trial decode of `path`'s first frames on `hardware`; True when it passes, always for the CPU. The trial keeps
    the frames on the chip, as `hwaccel_args` alone would fall back to the CPU without a word on a PC that lacks the
    adapter."""
    adapter = DECODE_ADAPTERS.get(hardware)
    if adapter is None:
        return True
    args = ['-nostdin', *hwaccel_args(hardware, on_chip=True), '-i', path, '-frames:v', '3', '-vf', DOWNLOAD_FILTER,
            '-f', 'null', '-']
    try:
        run(args, timeout=20)
    except (OSError, RuntimeError) as e:
        logger.info('%s does not decode %s: %s', hardware.value, path, e)
        return False
    return True
