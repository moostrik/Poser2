"""The clip encodes, ffmpeg's output options from the codec to the pixel format it is given: H.264 on each chip, and
the screen recorder's HEVC master; the one-frame trial of an encode, and the trial that picks a chip whose H.264
encoder works."""

import logging
from .clip_writer import ClipInput
from .hardware import ClipCodec, Hardware, encoder_name
from .process import available, run

logger = logging.getLogger(__name__)


# quality options and the pixel format each chip's h264 encoder takes
H264_OPTIONS: dict[Hardware, tuple[list[str], str]] = {
    Hardware.iGPU: (['-global_quality', '20'], 'nv12'),
    Hardware.GPU:  (['-preset', 'p4', '-rc', 'vbr', '-cq', '20', '-b:v', '0'], 'yuv420p'),
    Hardware.CPU:  (['-crf', '18', '-preset', 'veryfast', '-threads', '4'], 'yuv420p'),
}
_AUTO_ORDER: list[Hardware] = [Hardware.iGPU, Hardware.GPU, Hardware.CPU]
# what hevc_nvenc is given for an input: xv30le is unpacked by ffmpeg to 16-bit planes on the CPU, which costs only
# the encode's time
_MASTER_PIX_FMT: dict[ClipInput, str] = {ClipInput.NV12: 'nv12', ClipInput.YUV444P: 'yuv444p',
                                         ClipInput.P010: 'p010le', ClipInput.XV30: 'yuv444p16le'}


def h264_encode(hardware: Hardware, quality: list[str] | None = None) -> list[str]:
    """h264 on `hardware` (not AUTO) at the constant quality options `quality`, the chip's own without them."""
    own, pix_fmt = H264_OPTIONS[hardware]
    return ['-c:v', encoder_name(ClipCodec.H264, hardware), *(own if quality is None else quality), '-pix_fmt', pix_fmt]


def master_encode(clip_input: ClipInput, quality: int) -> list[str]:
    """HEVC on the GPU at constant quality `quality`, from YUV planes in BT.709 video range: the slowest preset with a
    full-resolution second pass and spatial and temporal adaptive quantization, tagged hvc1 and BT.709 video range."""
    return ['-c:v', encoder_name(ClipCodec.HEVC, Hardware.GPU), '-preset', 'p7', '-tune', 'hq', '-multipass',
            'fullres', '-rc', 'vbr', '-cq', str(quality), '-b:v', '0', '-spatial-aq', '1', '-temporal-aq', '1',
            '-tag:v', 'hvc1', '-pix_fmt', _MASTER_PIX_FMT[clip_input],
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']


TRIAL_SIZE: int = 256      # px, the trial frame's side; NVENC refuses frames 128 wide and less


def encode_works(encode: list[str], name: str) -> bool:
    """A one-frame trial of ffmpeg's output options `encode`, named `name` in the log; True when it passes."""
    args = ['-nostdin', '-f', 'lavfi', '-i', f'color=c=gray:size={TRIAL_SIZE}x{TRIAL_SIZE}:rate=15', '-frames:v', '1',
            *encode, '-f', 'null', '-']
    try:
        run(args, timeout=20)
    except OSError as e:
        logger.warning('%s trial failed: %s', name, e)
        return False
    except RuntimeError as e:
        logger.info('%s not usable: %s', name, e)
        return False
    return True


def encoder_works(hardware: Hardware) -> bool:
    """A one-frame trial h264 encode on `hardware`; True when it passes."""
    return encode_works(h264_encode(hardware), hardware.value)


def pick_encoder(preference: Hardware = Hardware.AUTO) -> Hardware:
    """The chip to encode on: the preferred one if its trial passes, else the first of the iGPU, the GPU, the CPU
    that does."""
    if not available():
        logger.error('ffmpeg or ffprobe is in neither tools\\ffmpeg nor the PATH: clips cannot be saved')
        return Hardware.CPU
    candidates = _AUTO_ORDER if preference == Hardware.AUTO else [preference, Hardware.CPU]
    for hardware in candidates:
        if encoder_works(hardware):
            if preference not in (Hardware.AUTO, hardware):
                logger.warning('%s not usable, using %s', preference.value, hardware.value)
            return hardware
    logger.error('No h264 encoder works, using %s anyway', Hardware.CPU.value)
    return Hardware.CPU
