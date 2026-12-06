"""The perception readout: an output's rate, latency and verdict, one `StreamMeter` per camera into the output's group."""

from collections.abc import Sequence

from modules.camera import StreamMeter


def update_readout(meters: Sequence[StreamMeter], now: float, requested_fps: float) -> None:
    """The cameras' meters of one output at `now`, against `requested_fps`; the worst camera's, by verdict then rate,
    shown, written last into the group they share. Without meters the group keeps its gray."""
    if not meters:
        return
    for meter in meters:
        meter.update(now, requested_fps)
    worst: StreamMeter = max(meters, key=lambda meter: (meter.health, -meter.fps))
    if len(meters) > 1:
        worst.update(now, requested_fps)
