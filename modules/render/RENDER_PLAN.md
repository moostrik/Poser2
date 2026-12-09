# Render plan

What is left to do in `modules/render`, and in topic A in the window loop of `modules/window`.

These stay as they are, on the user's word:

- The similarity's thresholds stay in `SimilarityLayer` (hd_trio's `render/layers/similarity/`).
- The 2D and 3D flow layers stay separate until the flow is finished: their code is not shared and their files are not regrouped.
- `CropLayer` stays in `modules/render/modules/perception`, because it cuts the image to the pose model's crop.

The pixel buffer and fence code of `general/screen_recording` is not in this plan: `gl.PixelBufferPool` holds it, and `ScreenCapture` and `ScreenPreview` use it (GL plan D1, built in d1be9840). The pack and unpack alignment constants and their set-back in those two files go in GL's alignment item, where every transfer sets its own alignment.

## A. From the tick to the screen

Owner: the window loop (`modules/window/window_manager.py`, `WindowManagerSettings`); in this plan on the user's word. Read at deep-flow 0cb06e0c1, the timing session and the apps' settings files at 3f2f65930; nothing was run. **(seen)** is read in the code, a document or a timing report of the repository, **(deduction)** is inferred, **(source)** is from a publication.

With v-sync the loop starts a tick the moment the paced swap returns: update, hold, draw, swap, and `_pace` does not wait **(seen)**. low_flow's tick is done after 5.2 ms (`Render update` 3.4, the fluid's GPU step 1.8; -sim, 2026-12-09) **(seen)**. Its picture then waits **(deduction)**:

- for the refresh, 11 ms, while newer captures arrive: the tick started too early;
- behind the picture before it, 16.7 ms: the driver holds one swapped picture in line while the loop makes the next (the hold keeps the line at one, [WINDOW.md](../window/WINDOW.md), *One frame in flight*), so every picture is shown one refresh late;
- in Windows, 16.7 ms more, if Windows composes the borderless window with the desktop.

A camera image is then on screen 33 ms after its tick started, where the tick's work and a margin would do. `Render latency` stops at the swap's return **(seen)** and shows none of it.

A go on this topic covers A1 and A2, on the user's word: their tables go to the user, and the questions below become steps from them.

1. **A1 Whether a picture waits in line is not measured.** WINDOW.md's table has the swap waiting 8.65 ms and one fence unpassed at 1288 of 1479 frame starts, in deep_flow **(seen)**; neither says at which refresh a picture is shown: the fence is polled just after the swap that made it, and the `glFinish` row has one unpassed at 863 frame starts too **(deduction)**. How Windows presents our windows is not known either. PresentMon shows when a picture is on screen, but for an OpenGL app not when its swap was called: such an app has "less instrumentation in the frame presentation process" **(source: PresentMon's README)**, so the loop's own stamp of the swap is read beside it. To do:
   - A timer for the paced swap's wait, `Render swap`, beside `Render draw`. A launcher argument `-stamps <timer>` beside `-timing`: the launcher keeps the stamp of every sample of that timer from the app's start (a sample's callback carries it) and the timing report holds them.
   - With Matthias at the PC, once: Intel PresentMon's console application downloaded into `F:\_scratch`, and his user in Windows' `Performance Log Users` group, then signed out and in **(source: PresentMon's README)**. Every capture after that is run by the PC session.
   - `scripts/present_capture.py`: PresentMon with `--qpc_time` from before the app's start, beside one timing run with `-stamps "Render swap"`, and the table's row from PresentMon's file and the timing report. One run of 60 s of `launcher.py -app low_flow -sim -ni -timing 60 -warmup 10` and one of deep_flow's, both on `20261203-114356_DeepMeasurement_v2`, the v-sync window fullscreen as both apps' `settings.json` have it **(seen)**: 3 minutes together.
   - Read per app: `PresentMode` (composed, or straight to the screen); per picture the time from the loop's stamp of its swap's call to PresentMon's time it is shown, at the median (over a refresh: a picture waits in line; under one: none does); the share of `MsBetweenDisplayChange` over a refresh (missed refreshes). A picture is PresentMon's row and the loop's swap of the same count from the window's first. The columns' names are checked against the version's help.
   - The table in WINDOW.md, with its date, commit, recording, settings and PresentMon's version.
   - Check: `modules/window/tests`, `modules/utils/tests` and pyright. A capture counts when PresentMon lists as many pictures for the window as the loop swapped, and `time.perf_counter` reads the counter PresentMon stamps with (one stamp of each at the script's start; both are Windows' performance counter **(deduction)**).
2. **A2 What the driver does around a swap is in no document.** How the loop keeps a picture out of the line depends on three things no source states for OpenGL on NVIDIA:
   - whether `wglDelayBeforeSwapNV` (`WGL_NV_delay_before_swap`: a sleep until a set time before the next synchronized swap, FALSE when called too late **(source: its specification)**) is there and sleeps in a borderless window;
   - whether a swap with no picture in line returns at once;
   - whether the call, with a picture still in line, waits for the refresh after that picture's.

   To do: `scripts/gl_swap_check.py`, beside `gl_clear_check.py`: a borderless v-synced window on the 3840 × 2160 monitor and a second window swapped at interval 0, a clear as its draw, four loops of 10 s under PresentMon: today's loop (swap, fence, hold: one frame in flight); the same with the call 8 ms before each swap; no frame in flight with the call; and that with every 60th frame made late on purpose. It stamps its own swaps and reads PresentMon's file as A1's script does. Per loop: the call's returns, the swap's wait, the time from a fence made to passed, and the time from swap to shown; its table in WINDOW.md. 40 s; it opens two windows on the PC. PyOpenGL lists the call in `OpenGL.raw.WGL.NV.delay_before_swap` **(source: its file list)**. Check: the first loop's swap wait and time from swap to shown are those of A1's capture, so the script stands for the app; each of the three questions is then read from one column as yes or no.

## Questions

1. **How the loop keeps a picture out of the line and starts its tick later.** The hold fixes one frame in flight, and the tick starts when the swap returns **(seen)**. Worked out: two settings on `WindowManagerSettings`, used while v-sync paces the loop, their defaults today's loop:
   - `frames_in_flight`, 1 or 0 (Microsoft's maximum frame latency, NVIDIA's pre-rendered frames **(source)**; WINDOW.md's own term). 1 is today's hold. At 0 the loop starts no tick while its last picture is in line. Its cost: the next tick's CPU work no longer runs beside the GPU's work on the last picture, so the whole tick has to fit in a refresh; a tick that ends after its refresh is shown a refresh later.
   - `delay_before_swap` in ms, with `delay_before_swap_enabled` (NVIDIA's term, the call's name **(source)**): before the update the loop sleeps in `wglDelayBeforeSwapNV` until that time before the swap; at most the refresh's period **(source: its specification)**. The time is the tick's work and a margin.
   - Where the call cannot be imported (`OpenGL.WGL` fails on Linux **(seen: PyOpenGL 3.1.10)**) or the driver lacks it, the loop runs without the delay and logs it once.
   - With them: `modules/window/tests/test_window_manager.py` (each setting's wait, and the loop as today at the defaults; the tests that hold today's loop stay as they are), WINDOW.md (the loop's table, *Pacing*, *One frame in flight*).
   - Their check: those tests and pyright. One run of 30 s of `launcher.py -app low_flow -sim -ni` with no frame in flight and a delay: it holds the display's rate with no error in the log. By the user's eye in the app: each setting switched while it runs, the picture stays smooth.

   Open until A1 and A2: whether a picture waits in line at all (when none does, `frames_in_flight` has nothing to fix); how the loop knows that its last picture is shown (a fence passes when the GPU is done, not at the refresh **(deduction)**); whether the call is there and sleeps.
2. **Which apps take the settings.** low_flow's tick is 5.2 of 16.7 ms; deep_flow's is 15.2 ms at the mean (`Render update` 4.59, `Render draw` 0.83, `GPU fluid` 9.79) and 18.4 at p95 (6.80, 1.35, 10.23), over the refresh (the baseline in `modules/flow/TIMING.md`, 2026-12-09) **(seen)**, and with `glFinish` after the swap it ran at 42 fps (WINDOW.md, 2026-11-20) **(seen)**; smile's `Render interval` is 33.3 ms at p95 (-sim, 2026-12-09) **(seen)**. Worked out: A1's captures again, back to back: low_flow as today, then with no frame in flight and a delay; deep_flow as today, then with one frame in flight and a delay, then with none and a delay. The delay is not fixed here, because with no frame in flight every tick over it misses a refresh: it is the app's work before the swap at p95, read from its run as today, plus the main thread's lateness after a wait at p95 (3.72 ms in white_space, WINDOW.md **(seen)**). A setting whose delay comes out over the refresh's period is not run (deep_flow with no frame in flight, by the baseline **(deduction)**). At most five runs, 6 minutes. An app's settings take what makes its time from capture to shown lower without more missed refreshes or drops: `Render latency` and the drops from the timing report, the time from swap to shown and the missed refreshes from the capture; the table in WINDOW.md. smile and hd_trio (no v-sync) stay as they are.
3. **Windows may hold a picture more.** Fullscreen is a borderless window **(seen)**. A window that Windows composes with the desktop is shown a refresh later than one handed straight to the screen **(source: Blur Busters 2017, measured with Direct3D games)**, and it gains nothing from v-sync off, hd_trio's setting. Worked out, only when A1 reads a composed `PresentMode` for a fullscreen window, with Matthias at the PC: in the NVIDIA control panel, for the app's `python.exe`, "Vulkan/OpenGL present method" set to "Prefer layered on DXGI Swapchain" **(source: Special K wiki)**; then A2's script and A1's capture again, also after a click on the operator window. It is kept when `PresentMode` reads an independent flip and the swap still paces the loop, `Render interval` at the refresh's period; one report has that pacing lost on three monitors (NVIDIA's forum, June 2026, with Vulkan) **(source)**. Kept, it is a line in WINDOW.md. When A1 reads a direct mode, this question leaves the plan.
4. **The display's rate.** deep_flow's camera runs at 50 fps (the mains), the display at 60 Hz: one tick in six has no new capture, and a capture waits 8 ms at the mean for its tick **(deduction)**. With a variable rate (G-Sync) the capture paces the tick and a picture is shown when it is swapped: no wait for a tick, no early start and no line, so the two settings of question 1 would not matter in that app **(deduction)**. The user wants experiments with it. Open: whether the PC's 3840 × 2160 monitor and the installation's display take a variable rate; whether NVIDIA's driver gives it to a borderless OpenGL window; what paces the loop when the swap no longer does. low_flow's camera at 60 fps is in low_flow's plan.

## Rules it touches

- Prefer the design with the lower latency, measured in the context of the app: A1, the questions.
- Run a test of the app or a GPU harness only on the user's go, and only what the plan names: A1, A2.
- A measured table names its kind, date, commit, recording and settings: A1, A2.
- A script sits in a `scripts/` folder: A1, A2.
- A thread that waits for a moment waits on a `utils.Waker`: question 1; the delay sleeps in the driver's call, which is tied to the refresh.
- Prefer not to read back from the GPU or wait on it inside a frame: question 1; no frame in flight is such a wait.
