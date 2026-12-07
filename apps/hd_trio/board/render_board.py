"""HD Trio render board — thread-safe shared data store for the HD Trio app."""

from modules.board import FrameStoreMixin, WindowStoreMixin, PerceptionFrameStoreMixin, CameraTrackletStoreMixin

from .sequencer_state import SequencerStateStoreMixin


class RenderBoard(FrameStoreMixin, WindowStoreMixin, PerceptionFrameStoreMixin, CameraTrackletStoreMixin,
                  SequencerStateStoreMixin):

    def __init__(self) -> None:
        FrameStoreMixin.__init__(self)
        WindowStoreMixin.__init__(self)
        PerceptionFrameStoreMixin.__init__(self)
        CameraTrackletStoreMixin.__init__(self)
        SequencerStateStoreMixin.__init__(self)
