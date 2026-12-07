"""SMILE's camera settings: the Vimba camera's (`VimbaCameraSettings`) with the app's sources around it, the image
from `input/` and the device readout, the OAK4's own (its rotation, rate and sensor, read with `-oak`), the webcam's own
(its rotation and rate, read with `-wc`), the faces' settings (the upload, the detector and smile's face finder), the
recording of the device's frames (the recorder, started and stopped by one pair of buttons), and, read only in -sim, the player of a recording and what the replay camera it feeds says of itself."""

from modules import camera
from modules.camera.oak4 import Oak4DeviceSettings, Oak4ReprojectionSettings, Oak4SensorSettings
from modules.camera.vimba import VimbaCameraSettings
from modules.camera.webcam import WebcamCameraSettings
from modules.perception import PerceptionHealthSettings, Runtime
from modules.perception.face import FaceDetectorSettings
from modules.recording import Container, PlayerSettings, RecorderSettings
from modules.settings import Field, Group, Pinned, Widget

from ..face import FaceFinderSettings


class _RecorderSettings(RecorderSettings):
    """smile records the device's color as a clip any player plays, its lines beside it: no depth."""
    container: Field[Container] = Field(Container.MP4, access=Field.INIT, visible=False, description="Chunk file: mp4 of the color with the lines beside")


class _Oak4Settings(camera.CameraSettings):
    """smile's OAK4: color frames only, no model and no depth on the camera (smile finds the faces), at the sensor's
    4K mode, since the portrait is cut from the full frame. Tilt correction stays off: smile needs none."""
    device: Group[Oak4DeviceSettings] = Group(Oak4DeviceSettings, description="The OAK4 to open, its link, load and temperature")
    imu:    Group[camera.ImuSettings]  = Group(camera.ImuSettings, description="The camera's IMU: its mount")
    sensor: Group[Oak4SensorSettings] = Group(Oak4SensorSettings, defaults={"resolution": camera.CameraResolution.P2160},
                                            description="The color sensor: its frame size, exposure, white balance and image")
    reprojection: Group[Oak4ReprojectionSettings] = Group(Oak4ReprojectionSettings, description="How the color frame is straightened")


class CameraSettings(VimbaCameraSettings):
    # the source: the camera device, or an image from input/ (whether a device was found or not)
    use_image:     Field[bool]      = Field(False, pinned=Pinned.MAIN, block=True, description="Use the selected image instead of the camera")
    image_options: Field[list[str]] = Field([""], access=Field.DISPLAY, visible=False, description="Images in input/")
    image:         Field[str]       = Field("", widget=Widget.text_select, options=image_options, description="Image in input/ used as the source")
    image_count:   Field[int]       = Field(0, access=Field.DISPLAY, label="Images", description="Number of images in input/")
    reload:        Field[bool]      = Field(False, widget=Widget.button, description="Rescan input/ for images")
    image_next:    Field[bool]      = Field(False, label="Next after capture", description="Image source: move to the next image in input/ after each capture")

    device:        Field[str]       = Field("none", access=Field.DISPLAY, block=True, description="Camera device in use")

    oak4:          Group[_Oak4Settings] = Group(_Oak4Settings, pinned=False)              # -oak: the OAK4, its own rotation and rate
    webcam:        Group[WebcamCameraSettings] = Group(WebcamCameraSettings)  # -wc: the webcam, its own rotation and its video
    face_detector: Group[FaceDetectorSettings] = Group(FaceDetectorSettings, defaults={"runner.runtime": Runtime.ONNX})  # the faces, what they measure, and its run
    perception_health: Group[PerceptionHealthSettings] = Group(PerceptionHealthSettings, description="Whether the face detector keeps up with the camera")
    face:          Group[FaceFinderSettings] = Group(FaceFinderSettings)            # SMILE's choice of a subject and its crop, the image ComfyUI starts from
    recorder:      Group[_RecorderSettings] = Group(_RecorderSettings)           # the device's frames as they come
    simulator:     Group[PlayerSettings] = Group(PlayerSettings)          # -sim: the recording played in place of the device
    replay:        Group[camera.replay.ReplayCameraSettings] = Group(camera.replay.ReplayCameraSettings, pinned=False)    # -sim: what the camera the recording plays says of itself
