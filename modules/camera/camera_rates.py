"""CameraRates: the rates of a camera's streams, into its readings."""

from modules.utils import FPS

from .settings import CameraReadings, RigCameraReadings


class CameraRates:
    """The rate records of one camera's streams. A backend adds each item as it arrives, on the thread it comes on;
    `update`, on the app's tick, writes the rates into the readings, so a stream that stopped falls to 0 there."""

    def __init__(self, readings: CameraReadings) -> None:
        self.readings: CameraReadings = readings
        self._video: FPS = FPS()
        self._tracker: FPS = FPS()
        self._depth: FPS = FPS()

    def add_video(self, arrival: float) -> None:
        self._video.processed(arrival)

    def add_tracklets(self, arrival: float) -> None:
        self._tracker.processed(arrival)

    def add_depth(self, arrival: float) -> None:
        self._depth.processed(arrival)

    def update(self, now: float) -> None:
        """The rates at `now` (perf_counter), into the readings."""
        readings: CameraReadings = self.readings
        readings.video_fps = round(self._video.get_rate_average(now), 1)
        readings.video_min_fps = round(self._video.get_rate_low(now), 1)
        if isinstance(readings, RigCameraReadings):
            readings.tracker_fps = round(self._tracker.get_rate_average(now), 1)
            readings.depth_fps = round(self._depth.get_rate_average(now), 1)

    def reset(self) -> None:
        """The camera closed: the records start again, and the readings are 0."""
        for rate in (self._video, self._tracker, self._depth):
            rate.reset()
        readings: CameraReadings = self.readings
        readings.video_fps = readings.video_min_fps = 0.0
        if isinstance(readings, RigCameraReadings):
            readings.tracker_fps = readings.depth_fps = 0.0
