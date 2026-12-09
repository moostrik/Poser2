# Panel

`modules/panel` is the settings panel: a NiceGUI page built from an app's settings tree (`modules/settings`), in a
process of its own, opened in an Edge app window or any browser on the network.

## Two processes

`PanelServer` (`server.py`) is the panel's only part in the app's process: one thread, `panel-link`, that starts
the panel process, sends it the tree and keeps the two in step. The panel process (`process.py`) runs NiceGUI on a
mirror of the tree ([SETTINGS.md, The mirror](../settings/SETTINGS.md#the-mirror)) and never imports the app, so
building a page or answering a client never holds the app's GIL. The messages are listed in `server.py`'s
docstring. A panel process that ends while the app runs is started again.

A tab talks to the panel process over the websocket only, without socket.io's polling. A tab left open from an
earlier run reconnects with a client id the new process does not know; NiceGUI refuses it and the tab reloads. On
polling, the refusal closes the session while the tab's next poll still names it, and engine.io logs that as an ERROR.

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

A group list's children ([SETTINGS.md, Group lists](../settings/SETTINGS.md#group-lists)) travel as a tree patch, as
JSON Patch does. The page's add, remove, move and enable go as they happen, in the pipe of the values, so they keep
their order; an add carries the child's id, kind, values and whether it is on, and the link binds or unbinds only that child's fields. The
app changes a list's children only on a load, so its tick sends a changed list whole, before the values
(`ValueDiff.lists`), and the panel replaces that list's children. A change the app refuses sends the list back.

The log drawer looks for new lines every `LOG_INTERVAL` (250 ms) while it is open, and holds at most as many lines
as its log buffer. It lies over the page's foot, so the page leaves room under a tab as high as the drawer is, none
while it is closed (`panel.drawerRoom`); a tab ends where its content does.

## Measured

A `DISPLAY` field written by the app, until a client shows it: two headless Chromium clients on a one-field tree,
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

## The header

One row at the row height (`page.header`): the file button at the left, where an app's File menu sits; the
app's name in the center, at the row's text size, as the app hands it to `PanelServer`, written out as the panel
writes every name ("Deep Flow", "HD Trio"; no text in the panel is in capitals); at the right the log and the address, then a wider gap with a thin
divider and the off button, red, at the far right, kept apart from the others. Its icons are one set, Material Icons
Outlined, at one size: their glyphs are equally high. On a touch screen (`pointer: coarse`) the off button asks "Stop
the app?" first; with a mouse it stops the app at once.

The address button (`address_button.py`) lists the PC's private addresses, the chosen one on top with its QR code
(`utils.qr_image`, as a PNG), so a phone opens the panel by its camera; a browser's share needs https, which the panel
has not. Last comes localhost's link, for a browser on the PC; it is never chosen. A pick on another address makes it the chosen one, kept in the panel's state file; a kept address the PC no
longer has gives way to the first choice: the address of the PC's default route, read from a UDP socket connected
to an outside address, which sends nothing, else the first listed. A public address is never listed; the panel
itself listens on every network (NiceGUI's `0.0.0.0`).

## Settings files

One file button (`file_button.file_button`) in the header holds the settings files, each of the whole tree
([SETTINGS.md, The store](../settings/SETTINGS.md#the-store)), as an app's File menu does. It is a folder icon, amber
while the values differ from the loaded file; its tooltip names the loaded file.

A group that takes presets has a preset icon (`preset_button.preset_button`): in a group box's title line after its
line (`GroupBox.title_end`), and for a tab in the tab row's actions while it is the active tab. A click on it does not
fold the group.

Both open one menu (`file_menu.FileMenu`), which keeps names and commands apart, opening before saving. First a grey
heading ("Files", "Presets") over the names, the loaded one checked: a pick loads it, and a small red delete icon at a
row's right deletes it after "Delete …?", where it is listed, without loading it first; a pick of the loaded name
loads it again. Then Save and Save as…, each with its icon. Save writes the loaded name without a question; with none
loaded it is Save as. The Save as dialog's Save is a plain white button. The settings files' menu
(`file_button.SettingsFileMenu`) loads a pick after "Discard changes?" when the values differ, adds Set as default,
the panel's own command, and a "Set as default" box in Save as; the default file's row has no delete icon, so the
default file is always there, and its name carries a small outlined star at its upper right, in the name's color. A
preset's menu (`preset_button.PresetMenu`) loads a pick at once and has no default. A dialog leaves the page where it
is: the body's own scrollbar, which Quasar gives it, is hidden.

The presets (`presets.Presets`) are the panel's, shared by every client: per group path the preset last loaded or
saved there in this panel session, which its menu checks and Save writes to; it is not saved. A settings file holds
values only, never which preset is loaded, so a preset saved over later changes no settings file. A preset has no
unsaved mark: amber means only that the values differ from the loaded settings file, which a preset's load makes
them where it changes a value. A load and a save go to the app over the link, as a settings file's do; the app
refuses a group that takes no presets.

The loaded file and its comparison are the panel's (`settings_file.SettingsFile`), shared by every client: the
panel compares its own mirror with the file, so the app holds nothing for it. At start the loaded file is the
default file, when it exists. A write to the mirror, by the page or by a value of the app that a file can hold, marks
the file for a comparison, made every `FILE_CHECK_INTERVAL` (250 ms, `process.py`). Only what a file is saved with is
compared: a `DISPLAY` or unsaved field an older file still holds is left out, and so are `INIT` fields, as a load cannot
change them. After a load the app's values arrive with the next link tick, so the icon can show amber for that
long.

The comparison gives the paths of the fields that differ (`SettingsFile.paths`, ``"<instance path>.<field>"``), so the
page marks where a change is, amber as the file button, a status (`marks.Marks`, one per client): a tab's name while
a path lies under it, the active tab's included; a group's title or a layer
row's name while a path lies under it, folded or open; a field's name while its path is in the set; a layer's `tune`
icon while a path lies in its overlay's group. Each element takes its path from the tree (`mirror.walk`), a layer
row its monitor's (`monitors.fluid_0`), not its list's. A file holds a shared value only at its source, so only the
source is marked; a layer list is marked whole. Save and a load compare again, so every mark clears; an
element the page builds again leaves the marks.

## The pinned bar

The bar above the tabs holds the pinned fields of the whole tree (`Pinned.MAIN`), in the order of the panel's cards; a pinned
field that is not `visible` is in the bar alone. The controls come first, then the read-only ones, the lights before the
rest. Beside its controls and its own readouts every app pins the same lights: `Camera` (but smile), `Output` and
`Drops`. `Output` is the rate of what the installation puts out. It shows the average over the last 10 s (`utils.FPS`) and is judged by its lows, as the average hides a missed refresh
(`output_verdict`): amber when the 1% low is under three quarters of the target, red when the 5% low is, grey for 10 s from its
first swap or light frame, and without a target. `Drops` is what all stages
dropped over the last 10 s: green without any, amber with one, red with one in each of those seconds, grey until 10 s after
the first picture (white_space: the first light frame); its hover and the log name the stages
([UTILS.md](../utils/UTILS.md#stage)). `Output`'s hover names the low that made it amber or red, against the target.

Each way through the app has one latency, the average of 10 s from the capture (`utils.Latency`), in whole ms; in -sim it
counts from the playback. With no item in those 10 s, as `Poses` without a player, it has no value (NaN) and the chip
shows a dash. An app names the render's, to the swap that first shows the image, after what the image carries:
`RGB-D` in deep_flow, `Segmentations` in low_flow and hd_trio, `Image` in smile. `Poses`, in every app with a pose
pipeline, is to the pipeline's last frame stage, before the prediction and the interpolation. A step's own latency is in
its group.

A light (`Widget.status`) shows its label in the color of its `Verdict`: grey, it cannot judge yet; green; amber, something is
off and the installation goes on; red, it does not. With `options` it shows the value of the field it names. With `reason`
it names the `Field[str]` in which whoever sets the light says why, the text it logs: the light's hover, over its word
and lamp, is that reason while it is not empty, else its description. A reason field is `Field.DISPLAY` and not
`visible`, so it has no box of its own.

## The tabs

The tabs' row holds, at its right, the actions on the active tab: its preset icon when it takes presets, a toggle that
hides its init fields, which cannot change after startup, then expand/collapse-all. The tabs' labels keep the names' case, as every name in the panel. A
field's entry carries `poser-field` and the classes it is hidden by (`controls.hide_css_class`); a block or a group
that shows no field hides by one CSS rule (`:has()` in `static/panel.css`). The tab row's expand/collapse-all opens or
folds every group of the tab, at every level. In the flow apps the viewports and their monitors are the render tab's last group,
`render.viewports`, with presets of their own ([RENDER.md](../render/RENDER.md#viewports)). The tabs keep their scroll arrows on a phone. The panel's state file keeps the active tab and each tab's
toggles. Each tab also keeps its scroll position, in the
browser's memory for as long as the page is open (`panel.keepTabScroll` in `static/panel.js`): a click on another tab
remembers the position on the active one, and the page scrolls back to the clicked tab's once its panel is drawn.

## Colors

The palette is the one place the panel's colors are written: named variables on `:root` in `static/panel.css`
(`--poser-page`, `--poser-tab`, `--poser-group`, `--poser-box`, `--poser-accent`, …), named by role, with a class per
role (`.poser-box`, `.poser-light-ok`, …). A box is a step lighter than what it sits on, as in Primer: a tab's body
`--poser-tab`, a group box and a layer list `--poser-group`; an inner box, a list or a menu, is `--poser-box`. The greys and borders follow the Render tab mockup; every blue and every color that carries
meaning is GitHub's dark theme, Primer (`@primer/primitives` 11.10.0, `dark.css`), used the way Primer uses them: a
status light is a lamp in its color, a log level keeps its text in its color. An action's role
(`dialog.ActionRole`) colors a dialog button's edge and word, or an icon button's icon: Primer's red
(`--poser-action-destructive`) for one that stops or loses something (Stop, Delete, Discard, the off icon), white for the rest (Cancel). An action is no setting, so the
header's actions and the dialogs differ from the settings' controls there.

`process.py` sets Quasar's brand colors from the palette (`ui.colors` with `var(--poser-…)`), one strength per name:
`primary` the accent, `positive`, `warning` and `negative` Primer's text colors, the others the accent. So a control
uses a brand name (`color=primary`) or a palette class, never a hex, a Tailwind grey or a Quasar color by name; a
setting brings no color of its own. A color field shows its own value. `tests/test_colors.py` holds the panel to this.
What each color and shape means is in [panel-look.md](../../.claude/rules/panel-look.md).

## Groups

A group (`controls.GroupBox`, built by `page.group_box`) folds, and starts folded; its open state is kept under its
path in the panel's state file, so each app remembers it between runs. Its depth, counted from the nearest
container, a tab's body or a layer's row, decides only its look. Every group is a group box: a thin edge with its
title and fold arrow in the top line, the way HTML draws a `fieldset` with its `legend`. Its fill is a step lighter at
each depth (`--poser-group` to `--poser-group-3`, three depths, deeper ones as the third), so with many settings a
glance shows where each group starts and ends and how deep it lies. Each depth costs 9 px of width a side. A group is
neutral: its edge grey, its fill the depth's grey, its title white, so a big group's subgroups are told apart by their
names and depths, not by a hue that every one of them would share. The controls keep the one accent, blue, where they
show what is on, chosen or how much, and on what is held while it is held (Quasar's `--q-primary` and
`--poser-accent`); the root's hue, blue, also marks the active tab and a held row. A highlighter icon (`ink_highlighter`, Material Symbols) at the right of a
group's title row highlights it (`highlight.Highlight`) in a highlighter marker's color, yellow, pink, green, blue or
purple, or none; no orange, which beside the amber unsaved mark reads as one. A saved highlight whose name is gone
is ignored. The highlight colors the group's edge
and gives it a faint tint, as by depth above; the groups inside it stay grey unless highlighted themselves, and the
controls inside it, its groups' included, take its hue in place of the blue. It is kept in the panel's state file
by the group's path, beside its open state; a path that no longer exists is not asked for. Folded, a group is its top line alone. Its group's description is its title's tooltip, and it greys
when inactive. A group with `active_when` builds its body again at each change of the field it names, greyed and
locked or live (`controls.GroupActivity`), as a control's lock is set when it is built. Every group has an expand-all icon beside its title: it opens or folds the group and the groups inside, so a tab of one group has one too.

A layer list's row is not a group but an item of the list (`controls.LayerRow`): its name, its `tune` icon, its eye
and its remove icon in one row, the whole row its drag handle; its settings open in an overlay, a container, so its own groups are group boxes.

### The grid

A group's fields lie on a 12-column layout grid, Bootstrap's and Material's, its columns 8 px apart (the gutter); a
box narrower than 560 px, a phone or a layer's row in a viewport row, has 4 columns, by a CSS container query on each
group's `.poser-fields`. A widget kind spans a fixed count of columns (`controls.SPANS`): a slider and a select 4,
three a row; a color 3, a color with alpha and a list 4; a vector 3 and a rect 5; a switch and a number 2; a button
1; a timeline and a textarea the whole row; a layer list 6, so the layer lists of one block sit two by two. A `width`
hint gives the span. In 4 columns a span of 1 or 2 stays and a wider one takes the row.

Every widget is one box of the grid's row height, 40 px, its name inside at the left and its control at the right
(`Control.box`, `Control.named`), so the widgets of a block line up top and bottom. A widget taller than a row, a
list or a textarea, is a whole number of rows high: the rows and the gutters between them. A layer list is as high
as its own rows, so it ends under its last layer.

A kind's span is a minimum: a widget grows column by column to the smallest span that fits its content, measured in
the browser (`panel.fitSpans`), so it still snaps and its text is never cut. A button, a
switch, a radio, a light, a number, a color with alpha, a vector, a rect and an init field fit their natural width (`Control.natural`); a slider fits its title; a
select fits its longest option, as a native select sizes itself, so it does not change size with its value; a
text box fits its title. A button and a light fill their cell, as a button in a Bootstrap column does, so neighbours
sit one gutter apart.

A field's `block` starts a block, an element of its own: a wrapping row of its fields, with no name; the fields before
the first `block` are a block too. Blocks share a line when they fit and a block that does not fit moves whole to the
next; a block longer than the row wraps inside. Fields and blocks are one gutter apart, so every field starts on a
column. The width alone decides, with no forced breaks, so a field hidden by a toggle drops out
and its block shrinks. This departs from Blender's and Unreal's one property per line to save vertical space.

A slider's track sits half a handle in from each side, so the handle is whole at both ends.

Every field has the one type scale and spacing of `static/panel.css`, nothing per field: 14 px a group's title,
semibold; 13 px a label and a value; 11 px a caption; 8 px between rows, between columns and inside a box, 16 px
between groups. The text has two levels: a group's title and a value in the page's text (Primer's
`fgColor-default`), a field's label muted (`fgColor-muted`).

### The phone

Below one breakpoint, 600 px, every tap target is at least 32 px high and a tap on a field's name shows its
description (`panel.showDescriptions`), which a tooltip shows on a hover. The page keeps clear of the notch and the
home bar (`viewport-fit=cover` and the safe-area insets).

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

A field that is one end of a share ([SETTINGS.md, Groups and sharing](../settings/SETTINGS.md#groups-and-sharing))
shows a small white link icon after its name, the owner and every target alike, as Figma and Blender mark a linked
property; its tooltip names the owner or the targets (`wiring_label`). Both ends stay editable, as the share runs
both ways.

### The number

A number (`Widget.number`, and a slider's value) is a `DragNumber` (`drag_number.py`, `drag_number.js`): a vertical
drag on a digit steps that digit's place, the ones, the tenths, …, once every 8 px, up raising it, clamped to the min
and the max, by pointer events, so a mouse and a touch alike; the held digit takes the group's hue. The pointer leaves
the digits' line at once, so it never covers them, and keeps its normal cursor. A click without a
drag types the value. Quasar has no draggable number. A ranged number shows a small upright bar beside its value,
filled to where the value sits in its range.

A read-only bool is a lamp in its box, lit in the hue when on and dark when off; a status light's colors are only a
verdict's (`Widget.status`).

### The layer lists

`LayerList` (`layer_list.py`) shows a group list ([SETTINGS.md](../settings/SETTINGS.md#group-lists)) as layers in
draw order, the bottom first, the textbook layer list (OBS's sources, After Effects' layers): a layer is made when it
is placed, with its own settings, and is gone when it is removed.

- A row is its child's `LayerRow`: its kind's name, a `tune` icon, an eye and a remove icon 12 px after the eye, so
  a tap on the eye does not hit it, in one row that does not fold (the textbook layer row: the options sit behind one properties icon). Its fold and highlight state,
  its overlay and its unsaved mark go by the child's id.
- A chip dropped into a list adds a new child of the kind where it is dropped, at its kind's starting values; no
  chip dims, so a list may hold two of a kind, two layers each drawn every frame. The remove icon removes the child and its settings.
- The eye turns the layer on or off (`SettingsList.set_enabled`), as the viewport's eye does the viewport: open in
  the hue when on, crossed and white when off (`controls.eye`), as it can be clicked. A layer that is off is not drawn
  and keeps its settings.
- A row dragged moves its child within its list or into another list of the same settings instance
  (SortableJS `pull`), with its id, its settings and whether it is on. The list follows its group list's changes (`on_change`), its
  own, another client's and a load's, and builds its rows again at each.
- A layer's whole row is its handle, a drag starting once the pointer moves 3 px (`DRAG_TOLERANCE`), so a click on
  its icons still works (SortableJS through NiceGUI's `make_sortable`, by pointer events, so a mouse and a touch
  alike); the held row takes the group's hue. The other lists (`SortableList`, `Checklist`, `Playlist`, `Order`) move
  their rows the same way, by a drag handle at the row's right.
- The `tune` icon opens and closes all the layer's settings in an overlay under the row, as wide as it
  (`page.overlay`): its fields and groups alone, built as in a tab (a monitor's `advanced` as a group box), without a
  title, so nothing repeats the row above it. The overlay is a menu, so it stays open while its controls are used and
  closes on a click outside it or on Escape. A layer whose settings show nothing has no `tune` icon. A layer's
  defaults come with a new layer: remove it and drop its chip again.
- The page passes its row builder in (`LayerCard`), so the list imports nothing of the page; the list unbinds its
  rows' controls when it builds its rows again.
- The list is a group box (`controls.GroupBox`) at its place's depth, its title the group's top line with its fold
  arrow and thin line; its open state is kept in the panel's state file. It shows while it holds layers, though
  they are not fields.
- A group list shows under its own name. A group of a bool field and one group list whose `switch` names that field
  (a viewport, `page._list_place`) shows as that list, titled with the group's name. At the title's
  right end its switch is a bare eye (`TitleSwitch`): open in the hue when on, crossed and white when off. The rows
  of a list that is off look as normal; the eye alone shows it. After the eye a white remove icon takes the list out
  at once, as a layer's does (`LayerLists.remove`): its layers and their settings go, and each later list moves one
  down with its layers, their ids, settings and eyes, and its own eye, so viewport 1 becomes viewport 0; the last
  list ends empty, its eye at its default. The page hands the group lists of one settings instance to one
  `LayerLists`.
- Each row is the panel's normal 40 px box (`LayerRow`), filled pitch black (`--poser-layer`), 8 px from the next
  as every box is; the held row takes the group's fill. The title's icons are 6 px apart.
- Above the lists of one settings instance a row of chips (`ChipRow`, `chip_row.js`), one per kind in the enum's
  order, drags a kind into any list, where it was dropped. A chip is a `LayerRow` without icons, a field of the grid
  spanning 2 columns, and drags whole. NiceGUI's `make_sortable` moves the dragged element
  itself, so the row drags SortableJS's own copy and the list builds its rows again from its group list.
- Of the lists of one settings instance each that holds a child shows, then the first empty one, the next list, so
  with none left the next list alone shows. It is a list as the others, its name, eye and remove included; its body is
  one dashed 40 px drop row reading "drag a layer here" in grey, under its empty rows, which take the drop. A dropped
  chip or layer ends the drop row; a list emptied of its last row goes. The other empty lists are hidden, as the
  render gives an empty viewport no space ([RENDER.md](../render/RENDER.md#viewports)).

## The window

`app_window.py` opens the panel in an Edge app-mode window on a profile of its own, under `LOCALAPPDATA`, not
`TEMP`: temp cleaners prune half a profile, and its broken HTTP cache then serves truncated page resources. The
window is opened on `localhost`, never `127.0.0.1`: Edge keys a window's saved position by host, and the dots are
lost in that key, so the position would never restore. The geometry from `PanelSettings` places the window on its
first run only; after that Edge restores it where the user left it. Edge relaunches itself, so the window is
opened and not tracked: the page it opens (`?app=1`) carries `self_close.js`, which closes the window when the
server is gone.
