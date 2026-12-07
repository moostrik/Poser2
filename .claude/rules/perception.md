---
description: "The perception package: GPU streams, callbacks, model files"
paths:
  - "modules/perception/**"
---
# Perception

- A reader inside the package lets its own stream wait for the item's event; the thread itself does not wait
- A tensor read on another stream than the one that made it is marked there (`record_stream`)
- A producer with readers inside and outside the package calls the inside ones first, then waits for its stream and calls its finished callbacks
- A model file's name says `_fp16` when it is FP16
- A model answers every image it is handed, None where it did not run
- Drive the player selector's tests synchronously through `_add_tracklet` / `_update_and_notify`
