"""The stages an app writes its OAK4 camera pipeline from, each its camera half beside its PC half (OAK4.md, the
stages)."""

from .depth import       CONFIDENCE_STREAM, DEPTH_STREAM, DepthControl, DepthModel, add_depth
from .detector import    DetectorControl, add_detector
from .models import      KEYPOINTS_OUTPUT, YOLO26N_ARCHIVE, YOLO26N_SEG_ARCHIVE, RTMPOSE_L_ARCHIVE, RTMPOSE_M_ARCHIVE
from .nms import         NmsNodes, add_nms
from .player_masks import PlayerMasksReceiver, add_player_masks
from .pose_crop import   CameraPoseCropSettings, PoseCropControl, PoseCropNodes, add_pose_crop, picker_gates
from .pose_gather import PoseGatherReceiver, add_pose_gather
from .pose_model import  add_pose_model
from .slot_join import   SlotJoinReceiver
from .tracker import     TrackerReceiver, TrackletEmit, add_tracker
