# hd_trio's plan

What is next for hd_trio, the app in [HD_TRIO.md](HD_TRIO.md): bring it in line with deep-flow's refactored modules,
step by step, module by module, then install it on location. **(seen)** marks what was read in the code (deep-flow at
cdd06cc4b), **(deduction)** what is inferred.

`main` is the hd_trio running at the museum, the working version; deep-flow is the target. Each pipeline is rebuilt
in turn: camera and perception, flow and render, pose. low_flow is the example. The three OAK-D cameras, one player
each, one fluid per screen, the sequencer's states, the intro figure, the Art-Net bars and the OSC to Max stay what they
are; old `.h5` pose recordings are read only by the research converter (h5py), and hd_trio writes none
(his card 2026-12-09). The OAK-D keeps its reprojection (rotation, mirror, warp, not cylindrical). It need not look
as it does today. Each topic moves its own settings into the tab of main's section that builds it, in the data's order
(camera, perception, pose, flow, render, sequencer, inout), and updates the documents it makes stale.

## A. The screens' chain: one stage per job, each with ports to monitor

The screens' chain, its stages each with ports to monitor, is in [HD_TRIO.md](HD_TRIO.md); the final picture stays
the composition's output, which viewport 0 shows on the screens (his word, 2026-12-09). What is left:

1. **The fluid's motion fade through its input.** Problem: the fluid's density fades by its player's motion, as in
   main's hd_trio (`FluidLayer` wrote `density.fade_time = 18 - motion² · 14`), but the motion reaches the fluid by a
   side method: `_run_fluids` calls `MotionFadeFluid2DLayer.set_motion`, which writes `MotionFadeFluid2D.fade_time`, a
   plain attribute its `_advect_density` reads **(seen)**. The states' fades of the fluid are its opacity in the final
   picture, as in main's show stages (`render_stages.py`), and stay in the final picture **(seen)**. Fix:
   hd_trio's fluid takes its own input, a `FluidInput` subclass with the player's `AngleMotion` beside the injections,
   which `_run_fluids` hands it (`set_input`); `MotionFadeFluid2DLayer` narrows its input to that subclass (`isinstance`; `FluidLayer`'s
   input is typed `FluidInput`) and works out the fade from the motion in its update, as now; `set_motion` and the attribute write go; `modules/` untouched. Check: hd_trio tests and pyright; the fade on
   the screens and `fade_time_used` by him.

## On location (later)

The refactored app goes to the site PC, which runs the old hd_trio until these pass (Matthias, 2026-12-06).

- **The camera test.** Problem: hd_trio's cameras on location (OAK-1 W, IMX378 at `P1080`) have not run the
  refactored camera code; its lens intrinsics are asked for the full sensor width while the mode reads the middle
  3840 of 4056 columns, so the focal is about 5 % short **(deduction)**; the fix is the camera plan's (its Open,
  [CAMERA_PLAN.md](../../modules/camera/CAMERA_PLAN.md)). To do at the first open: each unit's `lens:` line reads
  about 92°, a straight edge stays straight from side to side, the frame rate and drops per camera on the pinned bar
  hold over a sequencer run, and a live recording with `mirrored` on (a live frame comes with `flip_h` on, which a -sim clip
  does not) plays back by hand with its poses on the figure.
- **The security and system audit.** Problem: the site PC runs unattended for weeks and has not been checked
  since the old app was installed **(site fact)**. To do, written down per item in HD_TRIO.md's install section:
  Windows and driver updates held as smile's rig is (README, "New PC"); what starts at login; automatic login and
  the account it uses; remote access in use, its accounts and passwords; the firewall's open ports, only what the
  installation needs (OSC to Max, Art-Net) on its network; the antivirus's exclusions; power and sleep settings; the
  clock's time source; disk space and where the logs and recordings grow; the installed Poser2 commit and venv.

## The rules it touches

- Keep settings files in sync with code changes: every step (`umu.json`, `studio.json`, the flow and viewports presets)
- Rely on running the real-time system for integration: the on-location camera test
