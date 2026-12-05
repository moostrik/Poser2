"""The pipeline an app runs on its OAK4: written by the app from the camera's stages, opened by the camera with each open
of its device (OAK4.md, the backend)."""

from typing import Protocol

import depthai as dai

from .depth_frames import DepthFrames
from .tracker import TrackletEmit


class CameraPipeline(Protocol):
    """What the camera needs from its app's pipeline. The camera keeps its parts (the device, the sensor or the clips,
    the video, the IMU, the IR lights, the system readings, the color warp and the depth part); the pipeline adds its
    stages to them, reads their outputs through its receivers and sets them through its controls. What the contract has
    not, such as poses or masks, the app asks of the pipeline."""

    def open(self, pipeline: dai.Pipeline, models: dai.Node.Output, fps: float, clock_offset: float,
             emit_tracklets: TrackletEmit, depth: DepthFrames | None) -> None:
        """At each open, before the device's `pipeline` starts: its stages added on `models`, the camera's copy of the
        color frames in the straight image, at `fps`; its queues opened, its receivers made, stamping through the
        device's `clock_offset` and handing each frame's tracklets to the camera's `emit_tracklets`, and its controls
        made. A Neural Depth stage it adds goes to the camera's `depth` part (`DepthFrames.link`), None for a camera
        without depth."""
        ...

    def video(self, timestamp: float) -> None:
        """A video frame captured at `timestamp` was handed over, on the video queue's thread."""
        ...

    def close(self) -> None:
        """The device closed: its controls unbound and its queues closed; it may open again."""
        ...
