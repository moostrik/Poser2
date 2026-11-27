"""What an OAK device reports through depthai, and its sensors' settings and controls, on depthai 2 and 3 alike: the
code both OAK backends share. Only the backends import it; the contract never loads depthai."""

from .capture_clock import capture_time, smoothed_latency
from .calibration import  read_lens_calibration, imu_rotation_to_camera
from .sensors import      log_connected_sensors
from .sequence_gaps import SequenceGaps
from .system_logger import add_system_logger
from .tracklets import    TRACKING_STATUS
from .device_settings import OakDeviceSettings
from .sensor_settings import AntiBanding, SensorSettings, ColorSensorSettings, IrLightSettings
from .sensor_control import SensorControl, ColorSensorControl, IrLightControl, ControlQueue, ToSensor, \
    ANTI_BANDING_MODES, sensor_region, has_ir_lights
