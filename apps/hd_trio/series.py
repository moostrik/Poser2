"""The values HD Trio plots over time, in lane order, and the timers that feed some of them."""

from enum import IntEnum, auto


class Series(IntEnum):
    CAMERA_INTERVAL =       0       # ms between video frames as the camera stamped them
    POSE_LATENCY_RAW =      auto()  # ms from a pose's capture to its keypoints out of the model (RAW stage)
    POSE_LATENCY_SMOOTH =   auto()  # ms from a pose's capture to the SMOOTH stage
    SEGMENTATION =          auto()  # ms the segmentation model takes on a set's crops
    CAPTURE_LATENCY =       auto()  # ms from a capture (an image and its results of one moment) to the board
    RENDER_INTERVAL =       auto()  # ms between render ticks
    GPU_MOTION =            auto()  # ms of GPU in the motion's measure
    GPU_BRIDGE =            auto()  # ms of GPU in the bridge
    GPU_FLUID =             auto()  # ms of GPU in the fluid's step
    WAIT_UPLOAD_SET =       auto()  # ms a set of the cameras' frames waits in the uploader's queue
    WAIT_UPLOAD_TRACKLETS = auto()  # ms a camera's tracklet message waits in the uploader's queue


# PerformanceTimer names, as each timer is called, to the series their samples feed
TIMER_SERIES: dict[str, Series] = {
    'video interval':           Series.CAMERA_INTERVAL,
    'Render interval':          Series.RENDER_INTERVAL,
    'Segmentation':             Series.SEGMENTATION,
    'GPU motion':               Series.GPU_MOTION,
    'GPU bridge':               Series.GPU_BRIDGE,
    'GPU fluid':                Series.GPU_FLUID,
    'Wait upload set':          Series.WAIT_UPLOAD_SET,
    'Wait upload tracklets':    Series.WAIT_UPLOAD_TRACKLETS,
}
