"""Session: one run of the sequencer, recorded or not, and the link between the session's two recorders."""

import logging
from threading import Lock

from modules.pose import PoseRecorder
from modules.recording import Recorder

from .settings import SessionGroup
from .hd_trio_sequencer import HdTrioSequencer

logger = logging.getLogger(__name__)


def connect_recorders(video_recorder: Recorder, pose_recorder: PoseRecorder) -> None:
    """The poses recorded with the video: into its folder, cut at its cuts, stopped at its stop."""
    video_recorder.add_start_callback(pose_recorder.start)
    video_recorder.add_cut_callback(pose_recorder.cut)
    video_recorder.add_stop_callback(pose_recorder.stop)


class Session:
    """Starts the sequencer and, with `record` on, the video recording, which the poses' follows; ends both. The sequencer's
    end ends it too. Its buttons, `start`, `stop` and `split`, are its card's; `recording` is the video recorder's
    own lamp."""

    def __init__(self, settings: SessionGroup, sequencer: HdTrioSequencer, video_recorder: Recorder,
                 pose_recorder: PoseRecorder) -> None:
        self.settings = settings
        self._sequencer = sequencer
        self._video_recorder = video_recorder
        self._lock = Lock()
        self._running: bool = False

        connect_recorders(video_recorder, pose_recorder)
        sequencer.add_end_callback(self.end)
        settings.bind(SessionGroup.start, self._on_start)
        settings.bind(SessionGroup.stop, self._on_stop)
        settings.bind(SessionGroup.split, self._on_split)

    def close(self) -> None:
        """Teardown: the settings bindings go."""
        self.settings.unbind(SessionGroup.start, self._on_start)
        self.settings.unbind(SessionGroup.stop, self._on_stop)
        self.settings.unbind(SessionGroup.split, self._on_split)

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

    def _on_split(self, _=None) -> None:
        self._video_recorder.split_chunk()
