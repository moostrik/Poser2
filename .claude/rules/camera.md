---
description: The camera package: its thread and what it hands over
paths:
  - "modules/camera/**"
  - "modules/recording/replay/**"
---
# Camera

- The camera's thread runs only the camera
- `modules/camera/oak4/` runs on depthai 3 in `.venv` (`install.bat`) and `modules/camera/oakd/` on depthai 2 in `.venv-oakd` (`install.bat oakd`); an app imports one of them, never both
- `oak_device/` holds only code that reads the same on depthai 2 and depthai 3
- The OAK-D gets no new stage on its device
- Stamp a frame or tracklet message once, where the backend hands it over, with its moment of capture where the device reports one, else its arrival
- The parts of one capture carry one stamp
- The same setting has the same name on every camera
- A setting that several cameras have is written once
- A camera's pipeline holds only the stages its settings ask for
- Prefer a PC stage for every stage a camera runs on its device, depth aside
- A camera refuses at open a setting its device cannot run
- A camera is agnostic of the stages before and after it
