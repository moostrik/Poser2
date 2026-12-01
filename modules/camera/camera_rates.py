"""CameraRates: the rates and latencies of a camera's streams, into its readings."""

from modules.utils import FPS, Latency

from .settings import CameraReadings, DepthReadings, RigCameraReadings


class CameraRates:
    """The rate and the latency records of one camera's streams. A backend adds each item as it arrives, with its
    capture time, on the thread it comes on; `update`, on the app's tick, writes them into the readings that have them, so a stream
    that stopped falls to 0 there."""

    def __init__(self, readings: CameraReadings) -> None:
        self.readings: CameraReadings = readings
        self._video: FPS = FPS()
        self._tracker: FPS = FPS()
        self._depth: FPS = FPS()
        self._video_latency: Latency = Latency()
        self._tracker_latency: Latency = Latency()
        self._depth_latency: Latency = Latency()

    def add_video(self, arrival: float, timestamp: float) -> None:
        self._video.processed(arrival)
        self._video_latency.add(arrival, timestamp)

    def add_tracklets(self, arrival: float, timestamp: float) -> None:
        self._tracker.processed(arrival)
        self._tracker_latency.add(arrival, timestamp)

    def add_depth(self, arrival: float, timestamp: float) -> None:
        self._depth.processed(arrival)
        self._depth_latency.add(arrival, timestamp)

    def update(self, now: float) -> None:
        """The rates and latencies at `now` (perf_counter), into the readings."""
        readings: CameraReadings = self.readings
        readings.video_fps = round(self._video.get_rate_average(now), 1)
        readings.video_age = round(self._video.get_age(now), 1)
        if isinstance(readings, RigCameraReadings):
            readings.video_latency = round(self._video_latency.get_average(now), 1)
            readings.video_latency_p99 = round(self._video_latency.get_percentile_99(now), 1)
            readings.tracker_fps = round(self._tracker.get_rate_average(now), 1)
            readings.tracker_latency = round(self._tracker_latency.get_average(now), 1)
        if isinstance(readings, DepthReadings):
            readings.depth_fps = round(self._depth.get_rate_average(now), 1)
            readings.depth_latency = round(self._depth_latency.get_average(now), 1)
            readings.depth_latency_p99 = round(self._depth_latency.get_percentile_99(now), 1)

    def reset(self) -> None:
        """The camera closed: the records start again, the readings are 0, and no frame has an age."""
        for record in (self._video, self._tracker, self._depth, self._video_latency, self._tracker_latency, self._depth_latency):
            record.reset()
        self.update(0.0)
