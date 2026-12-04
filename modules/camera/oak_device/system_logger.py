"""An OAK's own report of its load: its system logger, on depthai 2 and 3 alike, and the memory and temperature both
report alike."""

from typing import Any

import depthai as dai

from .device_settings import OakDeviceSettings

SYSTEM_RATE_HZ: float = 1.0     # how often the camera reports its CPU, memory and temperature


def add_system_logger(pipeline: dai.Pipeline) -> dai.Node.Output:
    """The camera's own report of its CPU, memory and temperature. It has no power and no NPU load."""
    system: dai.node.SystemLogger = pipeline.create(dai.node.SystemLogger)
    system.setRate(SYSTEM_RATE_HZ)
    return system.out


def system_readings(settings: OakDeviceSettings, msg: Any) -> None:
    """The DDR memory in use (%) and the chip's temperature (°C) of a system message into the device's settings; the
    CPU is each device's own."""
    settings.memory = msg.ddrMemoryUsage.used / msg.ddrMemoryUsage.total * 100.0
    settings.temperature = msg.chipTemperature.average
