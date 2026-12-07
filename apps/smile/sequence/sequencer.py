from enum import IntEnum
from threading import RLock
from typing import Callable
import pytweening as easing

from modules.utils import Broadcast

from .settings import SequencerSettings, easing_function

class SequenceType(IntEnum):
    NONE            = 0         # Nothing happens, last diffusion shown
    BLOOM           = 1         # The last diffusion blooms
    FADE            = 2         # The last diffusion fades to the camera
    CAMERA_EMPTY    = 3         # The camera, nobody qualifies: the charge is empty
    CAMERA_DETECT   = 4         # A face is charging (or its charge is draining) toward the flash
    FLASH           = 5         # Capture, Flash in
    CAPTURE         = 6         # MOMENT of capture
    ASK             = 7         # Capture, Flash out
    CONTROL_0       = 8         # Preparing first Control Net
    CONTROL_1       = 9         # Preparing second Control Net
    CONTROL_2       = 10        # Preparing third Control Net
    DIFFUSION       = 11        # Diffusion, creating image
    DIFF_LOOP       = 12        # Diffusion, creating images in loop
    TIMEOUT         = 13        # Diffusion, showing image
    RESET           = 14        # MOMENT of reset

SequenceTypeNames: list[str] = [member.name for member in SequenceType]

class AnimationType(IntEnum):
    NONE            = 0         #
    BLOOM           = 1         # The last diffusion blooms
    FADE            = 2         # The last diffusion fades to the camera
    CAMERA_IN       = 3         # Show camera, Idle
    CAMERA_OUT      = 4         # Showing camera, a face is charging: progress is the charge
    FLASH_IN        = 5         # Flash in, the capture routine
    FLASH_OUT       = 6         # Flash out, prepearing control nets
    DIFFUSE_IN      = 7         # Diffusion, creating image
    DIFFUSE_OUT     = 8         # Diffusion, looping, showing image

# the names the Max patch selects on (`/state`): the bloom and the fade go by the patch's DESTRUCT_IN and DESTRUCT_OUT
STATE_NAMES: dict[AnimationType, str] = {AnimationType.BLOOM: 'DESTRUCT_IN', AnimationType.FADE: 'DESTRUCT_OUT'}
AnimationTypeNames: list[str] = [STATE_NAMES.get(member, member.name) for member in AnimationType]

def ani_type_from_seq_type(seq: SequenceType) -> AnimationType:
    if seq == SequenceType.BLOOM:
        return AnimationType.BLOOM
    if seq == SequenceType.FADE:
        return AnimationType.FADE
    if seq == SequenceType.CAMERA_EMPTY:
        return AnimationType.CAMERA_IN
    if seq == SequenceType.CAMERA_DETECT:
        return AnimationType.CAMERA_OUT
    if seq >= SequenceType.FLASH and seq <= SequenceType.ASK:
        return AnimationType.FLASH_IN
    if seq >= SequenceType.CONTROL_0 and seq <= SequenceType.CONTROL_2:
        return AnimationType.FLASH_OUT
    if seq == SequenceType.DIFFUSION:
        return AnimationType.DIFFUSE_IN
    if seq >= SequenceType.DIFF_LOOP and seq <= SequenceType.RESET:
        return AnimationType.DIFFUSE_OUT
    return AnimationType.NONE

class SequenceState():
    def __init__(self) -> None:
        self.type: SequenceType = SequenceType.NONE
        self.previous_type: SequenceType = SequenceType.NONE
        self.start_time: float = 0.0
        self.start_time2: float = 0.0
        self.charge: float = 0.0            # 0..1: how long a face has held its qualification; 1 starts the flash
        self.charge_time: float = 0.0       # when the charge was last moved

class SequenceMessage():
    def __init__(self, type: SequenceType, progress: float, initial: bool = False, value_1: float = 0.0, value_2: float = 0.0,
                 timestamp: float = 0.0) -> None:
        self.sequence_type: SequenceType = type
        self.animation_type: AnimationType = ani_type_from_seq_type(type)
        self.progress: float = progress
        self.initial: bool = initial
        self.value_1: float = value_1
        self.value_2: float = value_2
        self.timestamp: float = timestamp       # the render frame's tick it was made at, s on `perf_counter`

Easing = Callable[[float], float]

def bloom_message(state: SequenceState, now: float, bloom_duration: float, bloom_easing: Easing, fade_duration: float, fade_easing: Easing) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type
        state.start_time = now

    duration: float = bloom_duration + fade_duration
    value: float = min((now - state.start_time) / duration, 1.0)
    value = bloom_easing(value)

    progress: float = min((now - state.start_time) / bloom_duration, 1.0)
    if progress < 1.0:
        return SequenceMessage(state.type, progress, initial, value)
    else:
        # the first FADE message: its values where a fade has them (value_1 the fade, value_2 the bloom)
        state.type = SequenceType.FADE
        return SequenceMessage(state.type, 0, initial, 0.0, value)

def fade_message(state: SequenceState, now: float, bloom_duration: float, bloom_easing: Easing, fade_duration: float, fade_easing: Easing) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type
        state.start_time2 = now

    duration: float = bloom_duration + fade_duration
    bloom_value: float = min((now - state.start_time) / duration, 1.0)
    bloom_value = bloom_easing(bloom_value)

    progress: float = min((now - state.start_time2) / fade_duration, 1.0)
    omission_value: float = fade_easing(progress)

    if progress < 1.0:
        return SequenceMessage(state.type, progress, initial, omission_value, bloom_value)
    else:
        state.type = SequenceType.CAMERA_EMPTY
        return SequenceMessage(state.type, 0, initial, 0)

CAMERA_STATES: tuple[SequenceType, ...] = (SequenceType.CAMERA_EMPTY, SequenceType.CAMERA_DETECT)

# a detector frame older than this says nothing about who is there now
FACE_STALE: float = 0.5

# the part of the flash in at which the capture is taken (the FLASH state ends there)
CAPTURE_AT: float = 0.5

def camera_message(state: SequenceState, now: float, rising: bool, charge_duration: float, drain_duration: float, easing: Easing = easing.linear) -> SequenceMessage:
    """The camera phase: the charge rises while a face qualifies and drains while none does.
    CAMERA_EMPTY with an empty charge, CAMERA_DETECT while there is some (progress is the charge),
    and the flash starts when it is full."""
    if state.previous_type not in CAMERA_STATES:
        # entering the camera phase: an empty charge, and the idle progress starts
        state.charge = 0.0
        state.charge_time = now
        state.start_time = now

    elapsed: float = max(0.0, now - state.charge_time)
    state.charge_time = now
    if rising:
        state.charge += elapsed / max(charge_duration, 1e-6)
    else:
        state.charge -= elapsed / max(drain_duration, 1e-6)
    state.charge = min(max(state.charge, 0.0), 1.0)

    current: SequenceType = SequenceType.CAMERA_DETECT if state.charge > 0.0 else SequenceType.CAMERA_EMPTY
    initial: bool = state.previous_type != current
    state.previous_type = current
    state.type = current

    if current == SequenceType.CAMERA_EMPTY:
        progress: float = min((now - state.start_time) / 1.0, 1.0)
        return SequenceMessage(current, progress, initial, 0.0)

    message = SequenceMessage(current, state.charge, initial, easing(state.charge))
    if state.charge >= 1.0:
        state.charge = 0.0
        state.type = SequenceType.FLASH
    return message

def pre_capture_message(state: SequenceState, now: float, duration: float, easing: Easing, delay: float) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type
        state.start_time = now

    progress: float = min((now - state.start_time) / duration, 1.0)
    value: float = easing(progress)
    if progress < delay:
        state.type = SequenceType.FLASH
        return SequenceMessage(state.type, progress, initial, value)
    else:
        state.type = SequenceType.CAPTURE
        return SequenceMessage(state.type, progress, initial, value)

def capture_message(state: SequenceState, now: float, duration: float, easing: Easing = easing.linear) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type

    progress: float = min((now - state.start_time) / duration, 1.0)
    value: float = easing(progress)
    state.type = SequenceType.ASK
    return SequenceMessage(state.type, progress, initial, value)

def post_capture_message(state: SequenceState, now: float, duration: float, easing: Easing = easing.linear, hold: float = 0.0, reveal: bool = False) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type

    elapsed: float = now - state.start_time
    progress: float = min(elapsed / duration, 1.0)
    value: float = easing(progress)
    message = SequenceMessage(state.type, progress, initial, value)
    # the flash out starts when the capture's depth is in and the full flash has stood for the hold
    if reveal and elapsed >= duration + hold:
        state.type = SequenceType.CONTROL_0
    return message

def control_message(state: SequenceState, now: float, duration: float, easing: Easing = easing.linear, first: bool = False) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type
        if first:
            state.start_time = now

    progress: float = min((now - state.start_time) / duration, 1.0)
    value: float = easing(progress)
    return SequenceMessage(state.type, progress, initial, value)

def diffusion_message(state: SequenceState, now: float, progress: float) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type
        state.start_time = now

    return SequenceMessage(state.type, progress, initial)

def timeout_message(state: SequenceState, now: float, duration: float, easing: Easing = easing.linear) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type
        state.start_time = now

    progress: float = min((now - state.start_time) / duration, 1.0)
    value: float = easing(progress)
    if progress < 1.0:
        return SequenceMessage(state.type, progress, initial)
    else:
        # progress stays full, as in reset_message: the lights and the music follow it
        state.type = SequenceType.RESET
        return SequenceMessage(state.type, 1.0, initial, 0)

def reset_message(state: SequenceState) -> SequenceMessage:
    initial = False
    if state.previous_type != state.type:
        initial = True
        state.previous_type = state.type

    state.type = SequenceType.BLOOM

    return SequenceMessage(state.previous_type, 1.0, initial)

SequenceMessageCallback = Callable[[SequenceMessage], None]

class Sequencer():
    """Time-based state machine of a visitor cycle. update() runs once per render frame, on the render
    thread; set_sequence() and the other setters are called from the generator, face and key threads.
    The flash starts when a face has held its qualification long enough (the charge, see
    camera_message). Two steps wait for the generator: the flash holds (ASK) until start_reveal(), and the grin
    (DIFF_LOOP) starts when the render's grin player starts playing. finish() ends the visitor (TIMEOUT)."""

    def __init__(self, settings: SequencerSettings) -> None:
        self.settings: SequencerSettings = settings
        self._state_mutex: RLock = RLock()
        self._message_callbacks: Broadcast[[SequenceMessage]] = Broadcast(name='sequence message')
        self.message: SequenceMessage = SequenceMessage(SequenceType.NONE, 0.0)

        self._state: SequenceState = SequenceState()
        self._state.type = SequenceType.CAMERA_EMPTY
        self._state.previous_type = SequenceType.NONE

        self.first_sequence: bool = True
        self.diffusion_progress: float = 0.0
        self._reveal: bool = False      # the capture's depth is in: the flash out may start
        self._finish: bool = False      # the generator is done: TIMEOUT follows the flash out
        self.blocked: bool = False      # no new sequence: the generator is not ready for a capture, or the raw camera is shown
        self._face_qualified: bool = False  # the newest detector frame has a qualifying face
        self._face_time: float = 0.0        # when that frame was made
        self._forced: bool = False      # a manual start: the charge rises without a face

        self.flash_out_start: float = 0.0
        self.flash_out_calculation: bool = False
        self.flash_out_history: list[float] = []
        self.flash_out_init: bool = True
        self._flash_out_measured: float | None = None  # Auto's duration, from the measured waits; None before one

        self.settings.bind(SequencerSettings.start, self._on_start)
        self.settings.bind(SequencerSettings.reset, self._on_reset)
        self.settings.bind(SequencerSettings.flash_out_auto, self._on_flash_out_auto)

    def close(self) -> None:
        self.settings.unbind(SequencerSettings.start, self._on_start)
        self.settings.unbind(SequencerSettings.reset, self._on_reset)
        self.settings.unbind(SequencerSettings.flash_out_auto, self._on_flash_out_auto)

    def update(self, now: float) -> SequenceMessage:
        """One render frame at the tick `now` (`perf_counter`): the state stepped, its message, stamped with `now`, to
        the callbacks. The callbacks run outside the state lock: they may set the sequence themselves."""
        with self._state_mutex:
            self.message = self._next_message(now)
            self.message.timestamp = now
        self._message_callback(self.message)
        return self.message

    def _next_message(self, now: float) -> SequenceMessage:
        s: SequencerSettings = self.settings
        message = SequenceMessage(SequenceType.NONE, 0.0)

        if self._state.type == SequenceType.NONE:
            pass
        elif self._state.type == SequenceType.BLOOM:
            message = bloom_message(self._state, now, s.bloom, easing_function(s.bloom_ease), s.fade, easing_function(s.fade_ease))
        elif self._state.type == SequenceType.FADE:
            message = fade_message(self._state, now, s.bloom, easing_function(s.bloom_ease), s.fade, easing_function(s.fade_ease))
        elif self._state.type in CAMERA_STATES:
            message = camera_message(self._state, now, self._rising(now), s.charge, s.drain, easing_function(s.charge_ease))
            if self._state.type == SequenceType.FLASH:
                self._forced = False
        elif self._state.type == SequenceType.FLASH:
            message = pre_capture_message(self._state, now, s.flash_in, easing_function(s.flash_in_ease), CAPTURE_AT)
            if message.initial:
                self._reveal = False
                self._finish = False
        elif self._state.type == SequenceType.CAPTURE:
            message = capture_message(self._state, now, s.flash_in, easing_function(s.flash_in_ease))
        elif self._state.type == SequenceType.ASK:
            message = post_capture_message(self._state, now, s.flash_in, easing_function(s.flash_in_ease), s.flash_hold, self._reveal)
        elif self._state.type == SequenceType.CONTROL_0:
            message = control_message(self._state, now, self.flash_out, easing_function(s.flash_out_ease), True)
            # the generator finished without a portrait to end the flash out: the capture stands as the result
            if self._finish and message.progress >= 1.0:
                self._state.type = SequenceType.TIMEOUT
        elif self._state.type == SequenceType.CONTROL_1:
            message = control_message(self._state, now, self.flash_out, easing_function(s.flash_out_ease))
        elif self._state.type == SequenceType.CONTROL_2:
            message = control_message(self._state, now, self.flash_out, easing_function(s.flash_out_ease))
        elif self._state.type == SequenceType.DIFFUSION:
            message = diffusion_message(self._state, now, self.diffusion_progress)
        elif self._state.type == SequenceType.DIFF_LOOP:
            message = diffusion_message(self._state, now, self.diffusion_progress)
        elif self._state.type == SequenceType.TIMEOUT:
            message = timeout_message(self._state, now, s.timeout)
        elif self._state.type == SequenceType.RESET:
            message = reset_message(self._state)

        self._measure_flash_out(message, now)
        s.flash_out_used = self.flash_out

        s.state = message.sequence_type.name
        s.state_progress = message.value_1
        s.animation = message.animation_type.name
        s.animation_progress = message.progress
        return message

    def _on_start(self, _=None) -> None:
        self.start_sequence()

    def _on_reset(self, _=None) -> None:
        self.reset()

    def _on_flash_out_auto(self, _=None) -> None:
        self.flash_out_history.clear()
        self._flash_out_measured = None

    @property
    def flash_out(self) -> float:
        """The flash out's duration in use (s): Auto's, while Auto is on and has measured one, else the user's."""
        measured = self._flash_out_measured
        return measured if self.settings.flash_out_auto and measured is not None else self.settings.flash_out

    def reset(self) -> None:
        self._forced = False
        self.set_sequence(SequenceType.RESET)

    def set_face(self, qualified: bool, face_time: float) -> None:
        """The newest detector frame: whether its subject qualifies, and when it was made."""
        with self._state_mutex:
            self._face_qualified = qualified
            self._face_time = face_time

    def _rising(self, now: float) -> bool:
        """Whether the charge rises this frame: a manual start, or a fresh qualifying face while
        new visitors are welcome (not paused, the generator ready)."""
        if self.blocked:
            self._forced = False    # a manual start does not wait for the block to end
            return False
        if self._forced:
            return True
        if self.settings.pause:
            return False    # no new visitors; the start button and the Enter key still work
        return self._face_qualified and now - self._face_time <= FACE_STALE

    def start_sequence(self) -> None:
        """A manual start: the charge rises to the flash without a face."""
        with self._state_mutex:
            if self.blocked or self._state.type not in CAMERA_STATES:
                return
            self._forced = True


    def start_reveal(self) -> None:
        """The capture's depth is in: start the flash out, once the full flash has stood for flash_hold."""
        with self._state_mutex:
            self._reveal = True

    def finish(self) -> None:
        """The generator is done: the result holds (TIMEOUT). With the capture's depth in and the flash
        still running (nothing was generated: skip_generation, or a failure right after the depth) the
        flash out plays first."""
        with self._state_mutex:
            if self._reveal and SequenceType.FLASH <= self._state.type <= SequenceType.CONTROL_2:
                self._finish = True
            else:
                self._state.type = SequenceType.TIMEOUT

    def set_sequence(self, type: SequenceType) -> None:
        with self._state_mutex:
            self._state.type = type

    def get_sequence(self) -> SequenceType:
        with self._state_mutex:
            return self._state.type

    def set_diffusion_progress(self, value) -> None:
        self.diffusion_progress = value

    def _measure_flash_out(self, message: SequenceMessage, now: float) -> None:
        """Auto's duration: the average wait, over the last ten visitors, from the flash out's start to the first
        portrait step, less 0.2 s, between 1 and 6 s."""
        if message.sequence_type == SequenceType.CONTROL_0 and message.initial:
            if self.flash_out_init:
                self.flash_out_init = False
                self.flash_out_calculation = False
                return
            self.flash_out_start = now
            self.flash_out_calculation = True

        if not self.settings.flash_out_auto:
            self.flash_out_calculation = False
            return

        if message.sequence_type == SequenceType.DIFFUSION:
            if message.initial:
                if self.flash_out_calculation:
                    self.flash_out_calculation = False
                    D: float = now - self.flash_out_start
                    self.flash_out_history.append(D)
                    if len(self.flash_out_history) > 10:
                        self.flash_out_history.pop(0)
                    duration = sum(self.flash_out_history) / len(self.flash_out_history) - 0.2
                    self._flash_out_measured = max(min(duration, 6.0), 1.0)

        if message.sequence_type < SequenceType.CONTROL_0 or message.sequence_type > SequenceType.CONTROL_2:
            if self.flash_out_calculation:
                self.flash_out_calculation = False

    def _message_callback(self, message: SequenceMessage) -> None:
        self._message_callbacks(message)

    def add_message_callback(self, callback: SequenceMessageCallback) -> None:
        self._message_callbacks.add_callback(callback)

    def remove_message_callback(self, callback: SequenceMessageCallback) -> None:
        self._message_callbacks.remove_callback(callback)

    def clear_message_callbacks(self) -> None:
        self._message_callbacks.clear()