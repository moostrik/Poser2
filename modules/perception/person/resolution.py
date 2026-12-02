"""The PC detector's input size, which the pipeline it is in fixes."""

from enum import IntEnum, auto


class Resolution(IntEnum):
    """The model's input sizes: the OAK-D blobs' 512x448, and the three the OAK4 detector comes in."""
    R512X448 = 0
    R480X384 = auto()
    R512X416 = auto()
    R640X512 = auto()

    @property
    def width(self) -> int:
        return RESOLUTION_DIMS[self][0]

    @property
    def height(self) -> int:
        return RESOLUTION_DIMS[self][1]

    @property
    def model(self) -> str:
        """The model's name at this size, the camera's model: YOLOv8n at the OAK-D's size, YOLO26n at the OAK4's; its
        file is `PersonDetectorSettings.model_file(model)`."""
        return f"{'yolov8n' if self == Resolution.R512X448 else 'yolo26n'}_coco_{self.width}x{self.height}"


RESOLUTION_DIMS: dict[Resolution, tuple[int, int]] = {  # (width, height)
    Resolution.R512X448: (512, 448),
    Resolution.R480X384: (480, 384),
    Resolution.R512X416: (512, 416),
    Resolution.R640X512: (640, 512),
}
