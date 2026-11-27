---
description: Pose Frame ECS data structures and pose feature definitions
paths:
  - "modules/pose/frame/**"
  - "modules/pose/features/**"
---
# Pose Data Guidelines

## Core contract

- Consumers read directly and handle NaN, not presence checks

## Frames are immutable carriers

- `Frame` carries pose identity, timestamps, and typed feature data
- Do not mutate frame payloads in place; produce enriched output frames instead
- Preserve existing pose data unless a transformation intentionally replaces it

## Immutability and ownership

- Feature data is immutable after construction
- For pose features, constructors may take ownership of numpy arrays and mark them read-only
- Do not add defensive copies in hot paths unless correctness requires it
- Mutations should be functional (create a new frame / feature output)

## Features

- Add a new feature type only when it represents stable pose-domain data that should flow through the Frame ECS
- Choose `BaseScalarFeature` for one value per element and `BaseVectorFeature` for fixed-size vectors per element
- Implement enum mapping, range metadata, and dummy creation consistently
- Keep NaN and score semantics aligned: invalid or missing values must carry score `0.0`
- Export new features from the package so the rest of the pose pipeline can use them explicitly

## Performance

- Avoid Python loops over numeric arrays in code that runs every frame
- Pre-allocate where it meaningfully reduces latency spikes
