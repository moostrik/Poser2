"""An OAK's own report of its load: its system logger, on depthai 2 and 3 alike, and the memory and temperature both
report alike."""

from typing import Any

import depthai as dai

SYSTEM_RATE_HZ: float = 1.0     # how often the camera reports its CPU, memory and temperature


def add_system_logger(pipeline: dai.Pipeline) -> dai.Node.Output:
    """The camera's own report of its CPU, memory and temperature. It has no power and no NPU load."""
    system: dai.node.SystemLogger = pipeline.create(dai.node.SystemLogger)
    system.setRate(SYSTEM_RATE_HZ)
    return system.out


def system_readings(msg: Any) -> tuple[float, float]:
    """A system message's DDR memory in use (%) and the chip's temperature (°C); the CPU is each device's own."""
    return msg.ddrMemoryUsage.used / msg.ddrMemoryUsage.total * 100.0, msg.chipTemperature.average
