"""The oak4 backend: an OAK4 camera on depthai 3, implementing `modules.camera.CameraSource`
behind the same contract as the OAK-D's `modules.camera.oakd`. It imports only on a depthai 3
install: `.venv`, built by `scripts\\install.bat`."""

from .. import require_backend

require_backend('oak4')

from .camera import     Camera
from .pipeline import   delivered_size
from .device import     CameraLink, get_device_list
from .models import     ModelChain, DETECTOR_SIZE, KEYPOINTS_OUTPUT, RTMPOSE_L_ARCHIVE, RTMPOSE_M_ARCHIVE
from .sensor import     DepthModel
from .pose_crop import  CameraEnterSettings, CameraPoseCropSettings, CameraStaySettings, picker_gates
from .settings import   DepthSettings, Oak4CameraSettings
from ..oak_device import CameraPersonDetectorSettings, IrLightSettings, OakReadings, WarpSettings
