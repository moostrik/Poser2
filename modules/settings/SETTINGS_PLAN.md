# Settings plan

Topic A: readings are for the user. The camera's own reads are the Video and Camera thread's (camera_health, oak4 and oakd cameras, the render's camera overlay).

## A. A component reads its own readings back

- A1. **smile's classes keep their own state, and main asks the generator** (apps/smile; its own CLAUDE.md read first). CLAUDE.md Settings says "A `Field.READ` value is for the user: its component writes it, and no code reads it", but in smile comfy/generator.py (connection.last_duration, connection.connected, connection.status), online/online.py (connected, invite_link, turns; turns is the real turn counter and moves with care), audio/laughter_test.py (laughter_samples), cam/camera.py (image_options), render/layers/credit_layer.py (credit_line) read their own readings back; each keeps the value in a plain attribute and writes the reading from it. main.py reads the generator's readings (connection.status for the "not ready" text, style_current for saving a clip); the generator hands each out through a small method. Behaviour does not change. Check: smile's tests, pyright. No apps.

## Rules it touches

- CLAUDE.md Settings: "A `Field.READ` value is for the user: its component writes it, and no code reads it"
