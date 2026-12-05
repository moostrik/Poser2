"""The OAK4's sensors: the color sensor and the stereo pair, the frame sizes asked of them and the ranges of their
controls."""

import depthai as dai

from ..geometry import CameraResolution, mode_size

# The color sensor (IMX586), and with a `DepthModel` the OV9282 stereo pair. A resolution label here is a delivered
# size; the Camera node picks the sensor mode from it.
SENSOR_SOCKET: dai.CameraBoardSocket = dai.CameraBoardSocket.CAM_A
STEREO_SOCKETS: tuple[dai.CameraBoardSocket, dai.CameraBoardSocket] = (dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C)

# The width over the height of the frame the Camera node crops itself: 5:4 at the sensor mode's rows, so the depth model's 8:5 frame is used further across than by a square.
FRAME_ASPECT: float = 5.0 / 4.0

# The direct frame's width is a multiple of this: the iGPU's H.264 decoder hangs on a clip of any
# other width (900 hangs, 896 and 720 play), so a frame of any other width cannot be replayed.
FRAME_WIDTH_ALIGNMENT: int = 16

# The stereo frames the depth model is fed
STEREO_SIZE: tuple[int, int] = (640, 400)


def direct_size(resolution: CameraResolution) -> tuple[int, int]:
    """The frame the Camera node crops itself: `FRAME_ASPECT` at the sensor mode's rows, the width on
    `FRAME_WIDTH_ALIGNMENT`."""
    rows: int = mode_size(resolution)[1]
    return (round(rows * FRAME_ASPECT / FRAME_WIDTH_ALIGNMENT) * FRAME_WIDTH_ALIGNMENT, rows)


# The color sensor's exposure and ISO ranges: where the IMX586 of an OAK-4-PRO-W clamps a manual value, measured at
# P720 and 60 fps, exposure's top the `CameraControl` docs'; the other ranges are both OAKs' (`oak_device`). Auto
# exposure goes up to 16277 µs at that rate.
EXPOSURE_RANGE:     tuple[int, int] = (  86, 33000)
ISO_RANGE:          tuple[int, int] = (  65, 16585)
DEPTH_SCORE_RANGE:  tuple[int, int] = (   0, 255  )     # confidence, edge and the temporal delta
FAR_LIMIT_M:        float           = 12.0              # the far slider's top, the recording's full scale: no limit
NO_FAR_LIMIT_MM:    int             = 65535
