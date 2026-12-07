"""HD Trio render board — thread-safe shared data store for the HD Trio app."""

from modules.board import (
    FrameStoreMixin, WindowStoreMixin, PerceptionFrameStoreMixin, CameraTrackletStoreMixin, TrackletStoreMixin,
    TimeSeriesStoreMixin,
)
from .sequencer_state import SequencerStateStoreMixin


class RenderBoard(FrameStoreMixin, WindowStoreMixin, PerceptionFrameStoreMixin, CameraTrackletStoreMixin,
                  TrackletStoreMixin[None], TimeSeriesStoreMixin, SequencerStateStoreMixin):
    def __init__(self) -> None:
        FrameStoreMixin.__init__(self)
        WindowStoreMixin.__init__(self)
        PerceptionFrameStoreMixin.__init__(self)
        CameraTrackletStoreMixin.__init__(self)
        TrackletStoreMixin.__init__(self)
        TimeSeriesStoreMixin.__init__(self)
        SequencerStateStoreMixin.__init__(self)
