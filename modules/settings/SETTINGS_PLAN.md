# Settings plan

Topic A: the camera tab of deep_flow and low_flow, third pass. Other apps only keep working; their tabs follow in their own refactor.

## A. The camera tab, third pass

- A1. **The readings show the mount, not the warp's copy of it** (modules/camera, modules/camera/oak_device, modules/camera/oak4). RigCameraReadings shows tilt_measured and roll_measured, what the IMU reads now, and tilt_corrected and roll_corrected, the reading the current straight image was made for; the image is rebuilt only when the reading moves TILT_STEP (0.25°), so the two differ by less than that, and the user can do nothing with the difference. tilt_corrected and roll_corrected leave the readings, with the code that writes them; the correction keeps its own tilt and roll. Check: the camera, oak_device and oak4 tests, each OAK app's tests, pyright.
- A2. **A camera's readings come last** (modules/camera, every camera backend). A camera's groups go in the order of use: first what sets it up, then what it reports. readings is declared in the base CameraSettings and narrowed in RigCameraSettings, so every group a backend adds (sensor, color, IR lights, warp) comes after it, and the measurements sit between groups the user sets. The readings become the last group of every camera's settings, by where the group is declared, not by an extra declaration to force the order. Saved values keep their paths. Check: the camera and settings tests, each app's tests, the file test before and after (no key moves), pyright.
- A3. **Chunks only where an app asks for them** (modules/recording, every app with a recorder). Every recorder cuts its recording into chunks of split_seconds, with a split button, but a flow app's recording is a measurement of a minute or two that needs one file; only the long show recordings of hd_trio and white_space need chunks. The chunk length and the split button move into a `chunks` group (ChunkSettings) that an app declares only when it chunks and hands to the recorder, as depth's IR lights are handed to the camera; without it the recorder writes one chunk from start to stop and runs no timer. deep_flow, low_flow and smile/cam lose split and the chunk length; hd_trio and white_space declare the group, their values moved with them. Check: the recording tests (a recorder without chunks writes one chunk; one with chunks splits as before), each app's tests, the file test before and after, pyright.

## Rules it touches

- CLAUDE.md Composition: "Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings"
- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- CLAUDE.md Composition: "Fix a problem where it is made, not where it shows"
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones"
