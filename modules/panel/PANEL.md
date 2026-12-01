# Panel

`modules/panel` is the settings panel: a NiceGUI page built from an app's settings tree (`modules/settings`), in a
process of its own, opened in an Edge app window or any browser on the network.

## Two processes

`PanelServer` (`server.py`) is the panel's only part in the app's process: one thread, `panel-link`, that starts
the panel process, sends it the tree and keeps the two in step. The panel process (`process.py`) runs NiceGUI on a
mirror of the tree ([SETTINGS.md, The mirror](../settings/SETTINGS.md#the-mirror)) and never imports the app, so
building a page or answering a client never holds the app's GIL. The messages are listed in `server.py`'s
docstring. A panel process that ends while the app runs is started again.

## How a value reaches the screen

The link thread reads the app's tree at its own tick, every `LINK_INTERVAL` (100 ms): `mirror.ValueDiff.changes()`
compares every field with the value last sent and sends the changed ones in one batch. The panel process sets the
batch on the mirror on NiceGUI's event loop. Every control that can change (all but `INIT` fields and buttons) is
bound to its field on the mirror, and to the field its `options` names, and shows the value in the callback. So
a value the app writes is on the screen at most one link tick later, and the page's work follows the values that
changed, not the number of controls or clients.

The bind is safe there because the mirror is written only on NiceGUI's loop: by the batches and by the controls'
own commits, which NiceGUI calls on its loop too. A control's callback can run inside another client's event
handler, in that client's slot, so `show()` only sets values on the elements the control built. A control's own
write is not shown back to it (`Control.write`, the echo guard). A client's controls unbind when NiceGUI deletes
the client (`client.on_delete`).

A value the user enters goes the other way at once: the control writes the mirror, the mirror's callback sends it,
and the link thread sets it on the app's tree, where the components' own callbacks run on `panel-link`.

The log drawer looks for new lines every `LOG_INTERVAL` (250 ms) while it is open, and holds at most as many lines
as its log buffer.

## Measured

A `READ` field written by the app, until a client shows it: two headless Chromium clients on a one-field tree,
20 writes 137 ms apart, back to back, cloud container, 2026-11-24.

| Page update              | Median | Max    |
|--------------------------|--------|--------|
| Poll every 250 ms        | 286 ms | 794 ms |
| Bind on the mirror       |  83 ms | 184 ms |

The link tick in the app, `ValueDiff.changes()` and the sends, timed per tick: deep_flow `-sim` on
`20261112-125832_measure_v2`, 300 ticks after a 10 s warm-up, the PC, 2026-11-24; 9.7 changed values per tick on
average. The tick is Python work, so it holds the GIL for most of its length and delays another Python thread by
at most that much, ten times a second **(deduction)**.

| Fields | p50     | p95     | Max     |
|--------|---------|---------|---------|
| 713    | 0.49 ms | 0.84 ms | 1.20 ms |

## The pinned bar

The bar above the tabs holds the pinned fields of the whole tree, in the order of the panel's cards; a pinned field
that is not `visible` is in the bar alone. It has three rows:

- The main row (`Pinned.MAIN`): the controls, then the read-only ones, the status badges first. Beside its controls
  and its show's own readouts every app pins the same ones: `Camera` (but smile), the rate of the data pipeline's result
  (but smile), `Output` and `Drops`. The data pipeline's result is `Perception` in the flow apps, the perception
  frames, and `Input` in hd_trio and white_space, the pose sets. `Output` is the rate of what the show puts out. Each
  rate is the average and the 1% low over the last 10 s (`utils.FPS`), green while the average is within 5 % of its
  target and the 1% low at least 90 % of it, and without a color when there is no target. `Drops` is what all stages dropped over the last 10 s.
- The latency row (`Pinned.LATENCY`), "Latency", folded until it is opened: each step's latency since the capture,
  average and 99th percentile in ms (`utils.Latency`), in the order the chain runs. The last is the end-to-end
  latency; the gap between two is that step's own time. In -sim it counts from the playback. A camera's chips (`Video`,
  deep_flow's `Depth`) are pinned in its readings, one per camera, with the id of its `cam_<id>` group in the label where
  the app has several. `Poses` times the poses to their hand-on, whoever makes them, and the display does not wait for them; beside it stands
  the perception frame join's, `Perception frames`, in low_flow `Segmentations`, as its frames are the mask's. A chip in ms shows whole ms.
- The drops row (`Pinned.DROPS`), "Drops", folded until it is opened: a chip for each stage that dropped, its items of
  the last 10 s and since the start of the run (`DropWarning.counts`, [UTILS.md](../utils/UTILS.md#stage)), red while
  the first is above 0; "none" without any. Which stages drop is not known when the tree is described, so the row is
  three lists in `PanelSettings`, filled by the link thread. The stages are in chain order, which each app gives
  `PanelServer` (`STAGES` in its `stages.py`): the board and the recorders are made before the cameras, so the order
  they are made in is not the chain's.

A status badge shows its label with OK or WARNING, or with `options` the value of the field it names, with the
fields joined to that one.

## The controls

`controls.py` holds one `Control` class per `Widget`. Their layout follows these principles:

- Prefer vanilla NiceGUI and Quasar primitives over custom-composed pseudo-widgets.
- Do not invent new visual widget types when an existing NiceGUI control can express the behavior.
- Keep builder logic thin: layout, labels, descriptions and spacing are centralized, not reimplemented inside
  each builder.
- A control has one title or label area; a description belongs to that area and never adds one.
- Avoid absolute positioning, magic offsets and one-off spacing hacks for field metadata.
- Compound controls only when one vanilla control cannot express the behavior; they still read like a standard
  field.
- Reuse the shared field structure for label, description, body and actions, so controls align.
- Prefer fewer nested rows and columns: the smallest NiceGUI structure that expresses the layout.
- Preserve declaration order and predictable placement.
- Treat mobile collapse behavior as a first-class requirement.
- Prefer CSS (parent-class toggling, cascading selectors) over client-side JavaScript for show/hide and styling;
  `ui.run_javascript` only when no CSS or NiceGUI API does it.

### The viewers' stacks

`ViewerStacks` (`Widget.viewer_stacks`) is the one control that shows the fields of other settings: the monitors',
wherever they sit in the tree. Its field is the viewers' switches, `options` names the list of the monitors' paths from
the root, and `count` the number of viewers shown. It binds the monitors' own fields and writes to them, so a monitor's
card and the stacks always show the same value. A path to a switch instead of a monitor's settings (the show's) is a
monitor without a place of its own, the lowest of viewer 0.

## The window

`app_window.py` opens the panel in an Edge app-mode window on a profile of its own, under `LOCALAPPDATA`, not
`TEMP`: temp cleaners prune half a profile, and its broken HTTP cache then serves truncated page resources. The
window is opened on `localhost`, never `127.0.0.1`: Edge keys a window's saved position by host, and the dots are
lost in that key, so the position would never restore. The geometry from `PanelSettings` places the window on its
first run only; after that Edge restores it where the user left it. Edge relaunches itself, so the window is
opened and not tracked: the page it opens (`?app=1`) carries `self_close.js`, which closes the window when the
server is gone.
