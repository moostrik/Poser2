# Utils

utils holds small tools with no domain that many packages share. It imports nothing else of the project, only the
standard library, numpy and OpenCV, for the QR code. Its folders group them by job: `geometry/`, `logging/`,
`smoothing/`, `time/`.

## QR code

`qr_image` draws a QR code, every module whole pixels, with the standard's quiet zone of four modules; `quiet_px`
reads that zone's width back from the image. smile's credit and the panel's address button draw it.

## Broadcast

A `Broadcast` is every callback list's type (CLAUDE.md, Concurrency). It is written `Broadcast[[X]]`, the argument
types in a list, the only form that also holds a callback without arguments (`Broadcast[[]]`).

- It copies its list under its lock and calls the callbacks outside it, so a callback may add or remove one, and a
  slow callback does not block a registration.
- It is an attribute of its producer, not a base class: a producer holds as many as it has outputs, and calling one
  works wherever a single callback is expected.
- `bool()` says whether any callback is registered, so a producer can skip building an item nobody hears.

## Health light

A `HealthLight` combines parts into one light of the panel: any part with a `name`, a `health` (`Verdict`) and a
`reason` (`HealthPart`). It gives the worst part's verdict, gray counted as green, and gray for `START_TIME` (10 s)
after its first update, as a part takes seconds to start; one log line as a part turns worse; and each part that is off
with its reason. It holds no settings: its owner writes `health` and `reason` into its own, so each light keeps its
label and its place on the panel. The rig's two lights use it: `CameraHealth` over the cameras and `PerceptionHealth`
over perception's streams.

## Stage

A `Stage` is the thread and inbox of a data pipeline's stage (CLAUDE.md, Data pipeline), the textbook SEDA stage: a
class that does a stage's job holds one and hands it the job (composition), as a producer holds its `Broadcast`s.

- One thread per stage, so the stage hands on its items in the order they came; a thread pool would not.
- The inbox is per key (a camera, a kind) and holds `size` items, or any number with `size=None`; a full key drops
  its oldest. Short inboxes keep the latency low: a stage that falls behind drops rather than queues.
- A dropped item keeps its place. The thread hands it to `drop` where it would have run, so the stage hands on its
  result through its usual callbacks in capture order, with what the stage says a dropped value is (NaN, None, empty).
- The job takes the items one by one, or all that wait as a batch (`batch`), for a stage whose work is cheaper per
  set (a tracker's tick).
- The drops are counted (`dropped`) and warned of from the stage's own thread, never from the callback
  that submits, at most once a second with the count since the last warning (`DropWarning`, which every drop count
  outside a stage uses too: the cameras' own, the player's frames, the players past a batch). A drop goes into one
  tally of the process as it happens, with its stage, the last 10 s (`DropWarning.recent`):
  the panel shows the 10 s of all stages as `Drops`, with `DropWarning.verdict`, and names in its hover the stages
  that dropped, each with its count (`DropWarning.stages`).
  A probe adds up a run's drops per stage from the log lines (`scripts/drop_tally.py`).
- A job or batch that raises is logged, and each of its items is dropped in its place: counted and handed to `drop`. A
  job sends last, once all it hands on is made, so nothing is sent twice; a `Broadcast` catches a failing callback. A
  `drop` that raises is logged, and the next item taken (CLAUDE.md, Error handling).
- `settle` waits until every item queued so far is handed on, for a stop that lets the last items through, and
  for tests that drive a stage step by step.
- A `setup` runs on the thread before the first item (a model loaded on its own thread); items that come meanwhile
  wait, and a failing setup ends the thread.

## Capture stream

A `CaptureStream` is one item of one camera kept by capture time, for a join (the perception frame join, the
recording join, the recorded poses). The parts of one capture carry one stamp ([CAMERA.md](../camera/CAMERA.md#the-contract)), so a
value is found by its stamp alone, with no tolerance. It is in utils, not in perception, as recording's join uses it
and perception imports recording.

## Latency and the timing session

A `PerformanceTimer` keeps a stretch of samples of one name. `launcher.py -timing <s>` runs a timing session
(`time/timing.py`): after the warm-up it keeps every sample of every timer for the given seconds, timers of one name
pooled, and writes their count, mean, p50, p95, p99 and max to a report beside the log, with the drops of every stage
in those seconds (`drops`, from `DropWarning.totals`), which `scripts/timing_compare.py` compares. An app's time series hears the same samples (`add_sample_callback`).
A sample carries a stamp (perf_counter, s): the one its adder gives, else when it was added. `-stamps <timer>` adds
the stamp and time of every sample of that timer from the app's start to the report (`TimerStamps`, `stamps`).

A `Latency` is the time from an item's capture to a hand-on. Each latency is also a sample of a timer of the
`Latency`'s name, which prints no line of its own, so the session reports it; the `Latency` keeps its own average of
the last 10 s for the panel. The names: `Render latency` (an image's capture to the swap that first shows it),
`motion latency` (a camera frame's capture to its motion), and each camera's and model's stream
(`camera.StreamMeter`) its `<name> latency`. A `StreamMeter` also times the interval between its items' stamps,
`<name> interval`; a stream stamped at its arrival (vimba's and the webcam's video) by its arrivals. The apps plot
`video interval` as the camera's interval.

## Box prediction

A `BoxKalmanFilter` (`smoothing/`) is a Kalman filter for one box: its center, width and height, each with a
speed, a constant-speed model with a white-noise acceleration, the form of the joints' filter
([POSE.md](../pose/POSE.md#noise-counted-in-the-box)). It is stepped by real time, not by frame, so a box measured
at its capture time is predicted to any later moment, and a missed or slower frame moves it as far as the time passed.

- `update(box, t)` steps to the box's capture time and corrects; `predict(t)` gives the box at `t` and changes
  nothing, so any number of readers can ask for their own moment.
- The noise is counted in the box's size, the estimated width for x and the width, the height for y and the
  height: `jitter` is the wobble of a still box as a fraction of its size, `level` the expected acceleration in
  box sizes per second squared. Both scale with the box, so the gain is the same for a box near and far, and in
  pixels as in fractions of the frame. They are read at each update.
- `nis` is the last update's normalized innovation squared, 1.0 on a still box when `jitter` fits; `gain` its
  position gains.
- The lag behind an accelerating box is the same at any box rate to first order only, as the acceleration is
  taken constant over a step.

## Waiting for a moment

On Windows a wait's timeout ends on the system's 15.6 ms tick (CLAUDE.md, Time). A `utils.Waker` waits on a
high-resolution waitable timer and an event together, so a wait ends at its deadline or at a wake.
white_space's light clock waits on one until 1 ms before its deadline and spins the rest, as LAYERS.md's
*The light clock* measures.

A 1 ms system tick (`timeBeginPeriod(1)`) is not used: Windows 11 drops it while the window is minimized. The
high-resolution timer (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`, Windows 10 1803 on) is not tied to the system tick;
`time.sleep` uses it since Python 3.11, and on Linux a timed `threading.Event.wait` is already this precise
**(deduction, from the documentation)**.

200 waits each in a script, and deep_flow `-sim` on `20261112-125832_measure_v2` (pose model on, recorded tracklets,
30 s measured after 10 s warm-up, 2026-11-20):

| What (ms)                                              | No tick             | 1 ms tick           | Waker               |
|--------------------------------------------------------|---------------------|---------------------|---------------------|
| a 1 ms wait, waited, mean / p95                        | 15.6 / 16.2         | 1.6 / 2.1           | 1.5 / 1.6           |
| the same, the window minimized                         |                     |                     | 1.6 / 1.8           |
| an 18 ms wait, waited, mean / p95                      | 31.1 / 32.0         | 18.5 / 19.0         | 18.4 / 18.7         |
| the same, the window minimized                         |                     |                     | 18.4 / 18.7         |
| a wake to waking, mean / p95                           | 0.02 (notify)       | 0.02 (notify)       | 0.09 / 0.23         |
| `time.sleep(0.001)`, mean / p95                        | 1.6 / 1.7           | 1.5 / 1.7           |                     |
| the player's frame gaps, mean / p95 / max              | 20.0 / 22.2 / 38.6  | 20.0 / 22.1 / 38.4  | 20.0 / 22.2 / 38.2  |
| the same, the window minimized                         |                     |                     | 20.0 / 21.9 / 30.4  |
| the replay tracklets, late, mean / p95 / max           | 7.9 / 14.5 / 16.7   | 0.7 / 1.5 / 2.6     | 0.4 / 0.9 / 3.0     |
| the same, the window minimized, mean / p95             | 7.7 / 14.5          | 7.9 / 14.7          | 0.4 / 1.0           |
| `Event.wait(0.001)` in the app, minimized, mean / p95  | 15.6 / 16.5         | 15.7 / 16.8         | 15.6 / 16.6         |
| the poses (RAW) after their capture, mean / p95        | 41.2 / 49.1         | 39.8 / 44.6         | 39.4 / 43.9         |
| the process's CPU, cores                               | 15.75               | 15.63               | 15.64               |

The Waker's wait to a wake ran in the script; the run's sync deadline was not reached: no frame waited for its
poses. Beside a thread busy in pure Python, a wake comes up to one tick late, the Waker's and `time.sleep`'s alike
(14.6 ms for a 1 ms wait): the woken thread asks for the GIL with a timed wait **(deduction)**.

Timers on a plain wait: white_space's motor sim (its falls are interpolated
from `perf_counter`, so a late wait does not move them), smile's start loop (a 20 ms poll for loaded clips, at
start-up only).
