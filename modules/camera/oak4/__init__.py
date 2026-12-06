"""The oak4 backend: an OAK4 camera on depthai 3, implementing `modules.camera.CameraSource`
behind the same contract as the OAK-D's `modules.camera.oakd`, and the stages an app writes its camera pipeline from
(`CameraPipeline`). It imports only on a depthai 3 install: `.venv`, built by `scripts\\install.bat`."""

from .. import require_backend

require_backend('oak4')

from .camera import     Camera
from .camera_pipeline import CameraPipeline
from .depth_frames import DepthFrames
from .device import     CameraLink, get_device_list
from .messages import   output_queue
from .sensor import     direct_size
from .device_readout import Oak4DeviceReadout
from .exposure_control import Oak4ExposureControl
from .settings import   DepthSettings, Oak4CameraSettings, Oak4DeviceSettings, Oak4ExposureSettings, Oak4ReprojectionSettings, \
                        Oak4SensorSettings
from .stages import     DepthModel, DetectorControl, KEYPOINTS_OUTPUT, MODELS, YOLO26N_ARCHIVE, YOLO26N_SEG_ARCHIVE, RTMPOSE_L_ARCHIVE, \
                        RTMPOSE_M_ARCHIVE, PlayerMasksReceiver, PoseCropControl, PoseGatherReceiver, \
                        SlotJoinReceiver, TrackerReceiver, TrackletEmit, CameraPoseCropSettings, add_depth, add_detector, add_nms, \
                        add_player_masks, add_pose_crop, add_pose_gather, add_pose_model, add_tracker, picker_gates
from ..oak_device import CameraPersonDetectorSettings, ColorControl, ColorSettings, IrLightSettings
