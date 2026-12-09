---
description: Pose nodes, trackers, windows, analytics and the pipeline builder
paths:
  - "modules/pose/nodes/**"
  - "modules/pose/trackers/**"
  - "modules/pose/window/**"
  - "modules/pose/analytics/**"
  - "modules/pose/pipeline/**"
  - "apps/*/pose/pipeline.py"
---
# Pose Processing Guidelines

## Pipeline

- An app declares its stages in `apps/<app>/pose/pipeline.py` as a `PipelineSpec`
- Only sources create poses; a stage's steps never add or remove one
- A stage's interpolators are the one crossing from the frame domain to an output domain
- A tick source joins at a stage the tick drives
- The crossing stamps a frame with the tick it was made on
- A stage emits a group record (`GroupRecord`) beside its poses: what belongs to everyone in the frame and to no single pose (a level, a gate, this tick's hits)
- Read the group record with `add_group_callback` or the board's `get_group`, on the same tick as the poses
- The group record follows the poses through the stages of a domain; across the crossing the latest record is held

## Nodes

- Extractors derive new features from existing pose features and return enriched frames
- Filters preserve frame identity while refining feature values over time
- Group nodes see every pose of a frame: `process` stamps the poses with what they derive from the group, `record` writes the group record

## Trackers

- Trackers maintain independent per-`track_id` state
- Reset a track's state when its player ends
