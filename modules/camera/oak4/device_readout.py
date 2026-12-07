"""Oak4DeviceReadout: an OAK4's device, what it reports of its load and its link into its group and its verdict on
the link."""

from typing import Any

from modules.utils import Verdict

from ..oak_device import system_readings
from .device import CameraLink
from .settings import Oak4DeviceSettings


class Oak4DeviceReadout:
    """The device's part of an OAK4 camera: the link it opened on, its load from its system messages, and its verdict
    on the tick: green on the link asked for, amber on the other, gray while closed."""

    def __init__(self, settings: Oak4DeviceSettings) -> None:
        self.settings: Oak4DeviceSettings = settings
        self.name: str = 'device'
        self.link: CameraLink = settings.link
        self.link_used: str = ''        # the link the open device is on; '' while closed
        self.health: Verdict = Verdict.GREY
        self.reason: str = ''

    def open(self, link_used: str) -> None:
        """The device opened on `link_used`, a `CameraLink` name."""
        self.link_used = self.settings.link_used = link_used

    def system(self, msg: Any) -> None:
        """A system message's CPU, memory and temperature into the group."""
        settings: Oak4DeviceSettings = self.settings
        settings.cpu = msg.cpuAvgUsage.average * 100.0
        settings.memory, settings.temperature = system_readings(msg)

    def close(self) -> None:
        """The device closed: no link, no readings."""
        settings: Oak4DeviceSettings = self.settings
        settings.cpu = settings.memory = settings.temperature = 0.0
        self.link_used = settings.link_used = ''

    def update(self) -> None:
        """The verdict on the link, into the group."""
        link_used: str = self.link_used
        if not link_used:
            self.health, self.reason = Verdict.GREY, ''
        elif link_used != self.link.name:
            self.health, self.reason = Verdict.AMBER, f'on {link_used}, not {self.link.name}'
        else:
            self.health, self.reason = Verdict.GREEN, ''
        self.settings.reason = self.reason
        self.settings.health = self.health
