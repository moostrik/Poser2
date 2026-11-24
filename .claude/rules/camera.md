---
description: The camera package: its thread and what it hands over
paths:
  - "modules/camera/**"
  - "modules/recording/replay/**"
---
# Camera

- The camera's thread runs only the camera
- `modules/camera/oak4/` runs on depthai 3 in `.venv` (`install.bat`) and `modules/camera/oakd/` on depthai 2 in `.venv-oakd` (`install.bat oakd`); an app imports one of them, never both
- Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the device reports one, else its arrival
