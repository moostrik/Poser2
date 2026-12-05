"""The oak4 backend: an OAK4 camera on depthai 3, implementing `modules.camera.CameraSource`
behind the same contract as the OAK-D's `modules.camera.oakd`, and the stages an app writes its camera pipeline from
(`CameraPipeline`). It imports only on a depthai 3 install: `.venv`, built by `scripts\\install.bat`."""

from .. import require_backend

require_backend('oak4')

from .camera import     Camera
from .camera_pipeline import CameraPipeline
from .control import    DetectorControl, PoseCropControl
from .depth_frames import DepthFrames
from .device import     CameraLink, get_device_list
from .messages import   output_queue
from .models import     KEYPOINTS_OUTPUT, YOLO26N_ARCHIVE, YOLO26N_SEG_ARCHIVE, RTMPOSE_L_ARCHIVE, RTMPOSE_M_ARCHIVE
from .nms import        NmsNodes, add_nms
from .pipeline import   add_depth, add_detector, add_pose_model
from .player_masks import PlayerMasksReceiver, add_player_masks
from .pose_crop import  CameraPoseCropSettings, PoseCropNodes, add_pose_crop, picker_gates
from .pose_gather import PoseGatherReceiver, add_pose_gather
from .sensor import     DepthModel, direct_size
from .settings import   DepthSettings, Oak4CameraSettings
from .slot_join import  SlotJoinReceiver
from .tracker import    TrackerReceiver, TrackletEmit, add_tracker
from ..oak_device import CameraPersonDetectorSettings, IrLightSettings
