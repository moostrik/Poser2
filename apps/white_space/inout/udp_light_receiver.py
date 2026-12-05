import socket
from threading import Thread
from time import time
from typing import Callable

from modules.settings import BaseSettings, Field, Widget

import logging
logger = logging.getLogger(__name__)


class UdpLightReceiverSettings(BaseSettings):
    port:         Field[int]   = Field(9001, min=1024, max=65535, widget=Widget.number_field, description="Incoming UDP port")
    verbose:      Field[bool]  = Field(False,                                                 description="Log received messages")
    counter:      Field[int]   = Field(0,    min=0,    max=99999, access=Field.DISPLAY,          description="Message activity")
    last_address: Field[str]   = Field("",                        access=Field.DISPLAY,          description="Last received message")
    last_time:    Field[float] = Field(0.0,                       access=Field.DISPLAY,          description="Wall-clock time of last received message")
    interval:     Field[float] = Field(0.0,                       access=Field.DISPLAY,          description="Interval between last two messages (s)")


class UdpLightReceiver:
    """Receives plain UDP packets and dispatches by exact string address.

    The sender does not need to support OSC — any UDP payload whose decoded
    text matches a registered address triggers the callbacks for that address.

    Example::

        receiver.bind("/WS/sensor/fall", lambda *_: on_bang())
    """

    def __init__(self, settings: UdpLightReceiverSettings) -> None:
        self.settings: UdpLightReceiverSettings = settings
        self._bindings: dict[str, list[Callable]] = {}
        self._running  = False
        self._thread: Thread | None = None
        self._counter: int = 0              # messages received, modulo 100000

    @property
    def running(self) -> bool:
        return self._running

    def bind(self, address: str, callback: Callable) -> None:
        if address not in self._bindings:
            self._bindings[address] = []
        self._bindings[address].append(callback)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._running = True
        self._thread = Thread(target=self._run, daemon=True, name="UdpLightReceiver")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _run(self) -> None:
        # No thread priority boost (see Conductor.run): the fall edge is timed by the gap between
        # packets, but a boost cannot jump the GIL queue — it only preempts the rest of the app.
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("0.0.0.0", self.settings.port))
            sock.settimeout(0.5)
            logger.info(f"listening on port {self.settings.port}")

            prev_time: float = 0.0
            while self._running:
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue

                try:
                    address = data.split(b"\x00")[0].decode("utf-8").strip()
                except UnicodeDecodeError:
                    if self.settings.verbose:
                        logger.warning(f"non-UTF-8 data ({len(data)} bytes) from {_}")
                    continue

                if self.settings.verbose:
                    bound = address in self._bindings
                    logger.info(f"'{address}'"
                                + ("" if bound else " (no binding)"))

                now = time()
                self._counter              = (self._counter + 1) % 100000
                self.settings.counter      = self._counter
                self.settings.last_address = address
                if prev_time:
                    self.settings.interval = now - prev_time
                self.settings.last_time    = now
                prev_time = now
                for callback in self._bindings.get(address, []):
                    try:
                        callback()
                    except Exception as e:
                        logger.warning(f"UdpLightReceiver callback error for '{address}': {e}")

        except OSError as e:
            logger.error(f"socket error on port {self.settings.port}: {e}")
            self._running = False
        finally:
            sock.close()
