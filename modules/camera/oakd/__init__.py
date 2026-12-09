"""The oakd backend: an OAK-D camera on depthai 2. It imports only on a depthai 2 install
(`.venv-oakd`, built by `scripts\\install.bat oakd`); the OAK4 runs on depthai 3 in `modules.camera.oak4`."""

from .. import require_backend

require_backend('oakd')

from .camera import     Camera
from .models import     ModelPipeline
from .exposure_control import OakExposureControl
from .settings import   OakColorSensorSettings, OakDeviceSettings, OakExposureSettings, OakReprojectionSettings, \
                        OakSensorSettings
from .warp_settings import WarpSettings
from ..oak_device import CameraPersonDetectorSettings, ColorSettings, IrLightSettings
