"""Deep Flow render board — thread-safe shared data store for the Deep Flow app."""

from modules.board import (
    FrameStoreMixin, WindowStoreMixin, InferenceFrameStoreMixin, CameraTrackletStoreMixin, TrackletStoreMixin,
    TimeSeriesStoreMixin,
)


class RenderBoard(FrameStoreMixin, WindowStoreMixin, InferenceFrameStoreMixin, CameraTrackletStoreMixin,
                  TrackletStoreMixin[None], TimeSeriesStoreMixin):

    def __init__(self) -> None:
        FrameStoreMixin.__init__(self)
        WindowStoreMixin.__init__(self)
        InferenceFrameStoreMixin.__init__(self)
        CameraTrackletStoreMixin.__init__(self)
        TrackletStoreMixin.__init__(self)
        TimeSeriesStoreMixin.__init__(self)
