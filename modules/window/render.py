from abc import ABC, abstractmethod
from typing import Any, Callable

from modules.utils import DropWarning, Latency
from .window_input import WindowInput
from .window_manager import WindowManager
from .window_settings import WindowManagerSettings


class Render(ABC):
    """A renderer: its update once a frame, its draw in each shown window, on the main thread's window loop."""

    def __init__(self, windows: WindowManagerSettings) -> None:
        """`windows` an app's `windows` group: the window loop's settings and its windows."""
        self.window_manager: WindowManager = WindowManager(self, windows)
        self._drawn: float = float('-inf')          # the capture time of the newest image drawn
        self._swapped: float = float('-inf')        # that of the newest one swapped
        self._latency: Latency = Latency()          # from an image's capture to its swap

    @property
    def input(self) -> WindowInput:
        """The windows' key, mouse and scroll input."""
        return self.window_manager.input

    @property
    def frame_timestamp(self) -> float:
        """The current frame's stamp (perf_counter, s), set before its update."""
        return self.window_manager.frame_timestamp

    @property
    def frame_interval(self) -> float:
        """Seconds from the last frame's stamp to this one's; 0 at the first frame."""
        return self.window_manager.frame_interval

    @property
    def frame_count(self) -> int:
        """The frames updated so far, this one included."""
        return self.window_manager.frame_count

    def add_update_callback(self, callback: Callable[[float], Any]) -> None:
        """Register a per-frame update callback; the loop calls it before the renderer's update with the frame's
        time (perf_counter, the stamp of the frame's update), the clock of everything that advances on the render tick."""
        self.window_manager.add_update_callback(callback)

    def remove_update_callback(self, callback: Callable[[float], Any]) -> None:
        """Unregister a per-frame update callback."""
        self.window_manager.remove_update_callback(callback)

    def set_drawn(self, timestamp: float) -> None:
        """The frame being made draws the camera image captured at `timestamp`."""
        self._drawn = max(self._drawn, timestamp)

    def on_swap(self, now: float) -> None:
        """The frame's windows are swapped, at `now`: a new image's latency, the first one told to the
        drops' tally, and the latency into the monitors."""
        if self._drawn > self._swapped:
            DropWarning.set_first_picture(now)
            self._swapped = self._drawn
            self._latency.add(now, self._drawn)
        settings: WindowManagerSettings = self.window_manager.settings
        settings.latency, settings.latency_p99 = round(self._latency.get_average(now)), round(self._latency.get_percentile_99(now))

    def run(self) -> None:
        """The window loop on the calling thread, the main thread, until the windows close."""
        self.window_manager.run()

    def stop(self) -> None:
        """Ask the window loop to end; from any thread."""
        self.window_manager.stop()

    def add_exit_callback(self, callback: Callable[[], Any]) -> None:
        """Register a callback invoked when the render window closes."""
        self.window_manager.add_exit_callback(callback)

    def window_size(self, window: int) -> tuple[int, int]:
        """A window's framebuffer size (pixels): known from `allocate` on."""
        return self.window_manager.window_size(window)

    @abstractmethod
    def allocate(self) -> None: ...
    @abstractmethod
    def deallocate(self) -> None: ...
    @abstractmethod
    def update(self) -> None: ...
    @abstractmethod
    def draw(self, window: int, width: int, height: int) -> None:
        """Draw window `window`, `width` × `height` pixels, in its own context."""
    @abstractmethod
    def on_window_resize(self, window: int, width: int, height: int) -> None:
        """A window's framebuffer size changed; in window 0's context, where the renderer's objects live."""
