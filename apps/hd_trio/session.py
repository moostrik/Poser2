"""Session: one run of the sequencer, recorded or not."""

import logging
from threading import Lock

from modules.inout import OscReceiver
from modules.recording import Recorder

from .settings import SessionGroup
from .hd_trio_sequencer import HdTrioSequencer

logger = logging.getLogger(__name__)


class Session:
    """Starts the sequencer and, with `record` on, the recording; ends both. The sequencer's
    end ends it too. Its buttons, `start` and `stop`, are its card's; `recording` is the video recorder's
    own lamp. OSC's `/start/recording` and `/stop/recording` start and end it, `/group/id` sets its `name`, on the
    receiver it is given (`osc`, made on its settings' `osc`)."""

    def __init__(self, settings: SessionGroup, sequencer: HdTrioSequencer, video_recorder: Recorder, osc: OscReceiver) -> None:
        self.settings = settings
        self._sequencer = sequencer
        self._video_recorder = video_recorder
        self._lock = Lock()
        self._running: bool = False

        sequencer.add_end_callback(self.end)
        settings.bind(SessionGroup.start, self._on_start)
        settings.bind(SessionGroup.stop, self._on_stop)
        osc.bind('/start/recording', self._on_osc_start)
        osc.bind('/stop/recording',  self._on_osc_stop)
        osc.bind('/group/id',        self._on_osc_group_id)

    def close(self) -> None:
        """Teardown: the settings bindings go."""
        self.settings.unbind(SessionGroup.start, self._on_start)
        self.settings.unbind(SessionGroup.stop, self._on_stop)

    def start(self) -> None:
        """Start the sequencer and, with `record` on, the recording named after `name`; a running session goes on."""
        with self._lock:
            if self._running:
                return
            self._running = True
        self._sequencer.start_show()
        if self.settings.record:
            self._video_recorder.start_recording(self.settings.name)

    def end(self) -> None:
        """End the sequencer and the recording; an ended session stays."""
        with self._lock:
            if not self._running:
                return
            self._running = False
        self._sequencer.end_show()
        self._video_recorder.end_recording()

    def _on_start(self, _=None) -> None:
        self.start()

    def _on_stop(self, _=None) -> None:
        self.end()

    def _on_osc_start(self, *_) -> None:
        self.start()

    def _on_osc_stop(self, *_) -> None:
        self.end()

    def _on_osc_group_id(self, gid: str, *_) -> None:
        self.settings.name = gid
