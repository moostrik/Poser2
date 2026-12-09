---
description: "The tracker package: device ids, ties, tests"
paths:
  - "modules/tracker/**"
---
# Tracking Guidelines

- A device id is valid for one device track only: after `REMOVED` its next holder is a new person
- Break ties by an id handed out in order, never by a timestamp
- In tests, send LOST and REMOVED as the device would
- Prefer to drive the panoramic tracker's tests synchronously through `_add_tracklet` / `_update_and_notify`
