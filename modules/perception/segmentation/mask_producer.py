from typing import Protocol

from modules.pose import FrameDict
from modules.settings import Field

from ..preprocessing import crop
from .image import ImageCallback


class MaskSwitch(Protocol):
    """The settings a mask producer is switched on and off by."""
    enabled: Field[bool]


class MaskProducer(Protocol):
    """What makes the players' masks from the segmentation's crops (RVM's `PersonSegmenter`, the camera's `CameraSegmenter`)."""
    @property
    def settings(self) -> MaskSwitch: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def submit(self, poses: FrameDict, crops: crop.CropImageDict) -> None: ...
    def add_segmentation_callback(self, callback: ImageCallback) -> None: ...
