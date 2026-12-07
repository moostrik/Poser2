"""SoundExtras: hd_trio's own messages in the sound's bundle, the sequencer's progress."""

import numpy as np

from modules.inout import OscMessage
from modules.pose import Angles, Frame, FrameDict
from modules.sequencer import SequencerState

from .hd_trio_sequencer import HdTrioSequencer


class SoundExtras:
    """Adds `/global/progress`, the sequencer's progress from its playlist; 0 in the blackout."""

    def __init__(self, sequencer: HdTrioSequencer) -> None:
        self._sequencer = sequencer

    def global_messages(self, frames: FrameDict, seq_state: SequencerState | None) -> list[OscMessage]:
        progress = self._sequencer.progress(seq_state) if seq_state is not None else 0.0
        return [("/global/progress", (float(progress),))]

    def player_messages(self, frame: Frame) -> list[OscMessage]:
        return []

    def inactive_messages(self, track_id: int) -> list[OscMessage]:
        return []

    def angle_values(self, frame: Frame) -> np.ndarray:
        return frame[Angles].values
