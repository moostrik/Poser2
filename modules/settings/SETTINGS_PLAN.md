# Settings plan

Topic A: the camera tab of deep_flow and low_flow, third pass. Other apps only keep working; their tabs follow in their own refactor.

## A. The camera tab, third pass

- A1. **The Camera light covers every track** (`modules/camera`, `modules/recording/replay`, every app with `CameraHealth`). A recording or a camera that lacks a track the app needs, poses say, plays on without it; only a log line at the folder probe says so. The light judges only the video rate and the mount: poses and players have no rate of their own (players come with the tracklets), and tracker and depth have a rate but no age. `CameraRates` counts the poses and gives the tracker, depth and poses an age, live (oak4 camera) and in replay (`replay.Camera`), with the matching readings fields. `CameraHealth` takes the app's tracks in its constructor and turns the light amber when a named track has had nothing for `MAX_AGE` (1 s), logging the camera and the track, as it does for the video. Check: the camera and replay tests (a camera without poses goes amber and names them; one with all its tracks stays green), each app's tests, pyright, a 10 s deep_flow `-sim` start (the light is green).
- A2. **The exposure region stays inside the frame** (`modules/camera/oak_device`, `modules/panel`; after the Interface thread's panel rebuild is in). `SensorSettings.exposure_region` is a fraction of the delivered frame, but the field has no min or max and the rectangle widget's four number boxes have no limits, so it takes values below 0 and above 1; the camera clamps them to the sensor without a word. The field gets `min=0.0, max=1.0`, and the rectangle widget bounds its boxes by a field's min and max, as the sliders do. Check: the settings, panel and oak_device tests, pyright.
- A3. **Exposure compensation brightens on +** (`modules/camera/oak_device`, OAK4). On the OAK4 both −1 and +1 make the image darker (seen by the user); our code sends the field's whole number unchanged to `setAutoExposureCompensation` (−9 to 9, the only steps the API takes). A probe with the OAK4 (`scripts/oak4_probe.py`, about 30 s, 5 s after any other OAK4 run): auto exposure on, compensation −3 to +3, a few seconds per step to settle, logging each step's mean frame brightness, exposure and ISO. If the camera brightens on + there, the cause is on our side (what reaches the control queue, or another control resetting it) and is fixed where it is made; if the device itself darkens on +, our side stays as it is and the finding is noted in CAMERA.md for an upstream report. Check: the probe's table before and after any fix, the oak_device tests, pyright.

## Rules it touches

- CLAUDE.md Composition: "Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings"
- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- CLAUDE.md Composition: "Fix a problem where it is made, not where it shows"
- CLAUDE.md API evolution: "Remove obsolete pathways instead of leaving parallel legacy ones"
