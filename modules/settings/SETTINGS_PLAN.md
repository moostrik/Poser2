# Settings plan

Topic A: readings are for the user. The camera's own reads are the Video and Camera thread's (camera_health, oak4 and oakd cameras, the render's camera overlay).

## A. A component reads its own readings back

- A1. **A class keeps its own count, the reading only shows it** (modules/inout, modules/recording, modules/video/screen, modules/window, modules/render/modules/flow, modules/flow, apps/white_space). CLAUDE.md Settings says "A `Field.READ` value is for the user: its component writes it, and no code reads it", but several classes read their own reading back as their state, adding one to a counter in the field, say. The class keeps the value in a plain attribute and writes the reading from it; behaviour does not change. Places from a name scan, each checked in the code first (a group may share a reading's name, and the scan may miss some): inout/osc_receiver.py (counter, unbound_counter); recording/recorder.py (join_queued); video/screen/screen_recorder.py (quality.max_duration); window/window_manager.py (shown_windows, monitors); render/modules/flow/monitor_2d_layer.py (names); flow/fluid_2d/fluid_2d.py and fluid_3d/fluid_3d.py (time; temperature is likely a group); white_space inout/udp_light_receiver.py (counter), light/conductor.py (playhead), statemachine/machine.py (current). A full search for reads of Field.READ fields outside the camera finds the rest. Check: the tests of each package it touches, pyright. No apps.
- A2. **smile's classes keep their own state, and main asks the generator** (apps/smile; its own CLAUDE.md read first). The same fault in smile: comfy/generator.py (connection.last_duration, connection.connected, connection.status), online/online.py (connected, invite_link, turns; turns is the real turn counter and moves with care), audio/laughter_test.py (laughter_samples), cam/camera.py (image_options), render/layers/credit_layer.py (credit_line) read their own readings back; each keeps the value in a plain attribute and writes the reading from it. main.py reads the generator's readings (connection.status for the "not ready" text, style_current for saving a clip); the generator hands each out through a small method. Behaviour does not change. Check: smile's tests, pyright. No apps.

## Rules it touches

- CLAUDE.md Settings: "A `Field.READ` value is for the user: its component writes it, and no code reads it"
