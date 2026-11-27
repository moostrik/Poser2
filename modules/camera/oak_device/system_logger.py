"""An OAK's own report of its load: its system logger, on depthai 2 and 3 alike."""

import depthai as dai

SYSTEM_RATE_HZ: float = 1.0     # how often the camera reports its CPU, memory and temperature


def add_system_logger(pipeline: dai.Pipeline) -> dai.Node.Output:
    """The camera's own report of its CPU, memory and temperature. It has no power and no NPU load."""
    system: dai.node.SystemLogger = pipeline.create(dai.node.SystemLogger)
    system.setRate(SYSTEM_RATE_HZ)
    return system.out
