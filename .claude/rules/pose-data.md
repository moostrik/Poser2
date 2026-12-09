---
description: Pose Frame ECS data structures and pose feature definitions
paths:
  - "modules/pose/frame/**"
  - "modules/pose/features/**"
---
# Pose Data Guidelines

- A frame and its feature data are immutable after construction
- A feature's constructor takes ownership of its numpy arrays and marks them read-only
- Add a new feature type only when it represents stable pose-domain data that should flow through the Frame ECS
- Choose `BaseScalarFeature` for one value per element and `BaseVectorFeature` for fixed-size vectors per element
- Avoid Python loops over numeric arrays in code that runs every frame
- Pre-allocate where it meaningfully reduces latency spikes
