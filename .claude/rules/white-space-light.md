---
description: White Space light layers and state machine — their inputs
paths:
  - "apps/white_space/light/**"
  - "apps/white_space/statemachine/**"
---
# Lights and state machine

- Read people from pose frames on the board (`get_frames`), never from the tracker's tracklets or observations
- Treat presence as the pose itself; a layer adds no presence test of its own
