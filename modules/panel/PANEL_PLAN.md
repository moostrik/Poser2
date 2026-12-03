# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The look: colors and group boxes

1. **A1 The panel in one palette, from Primer.** Problem today, seen in code: the colors are written at about 70 places
   over seven files, in four forms, and none is named after its role:
   - Tailwind/Quasar grey classes: the cards' depth tints `DEPTH_BG` (`bg-grey-9` … `bg-grey-5`, #424242 to #bdbdbd,
     lighter with each level; `controls.py`, used in `page.card` and the path select's levels), the tab body
     `bg-grey-10`, the pinned bar `bg-grey-9`, a tooltip chip `bg-grey-8`, a hidden toggle `text-grey-7`, the header
     `text-white`.
   - Hex in Python and JS: the header and tab strip `bg-[#121212]` (`page.py`), the log drawer's backgrounds, border
     and level colors (`log_drawer.py`), the knob's gradient (`knob.js`), the shutdown overlay (`static/panel.js`).
   - Hex in `static/panel.css`: the share marks, the knob's track, body, pointer, border and editor, the log drawer's
     handle, the layer lists' box.
   - Quasar color props: `color=primary`, `grey`, `negative`, `warning`, `grey-7` on buttons and badges
     (`controls.py`, `file_controls.py`, `log_drawer.py`, `page.py`), the lights' `VERDICT_COLORS` (`positive`,
     `warning`, `negative`, `grey-8`), and `var(--q-primary)` in the active-row tint (`controls.py`) and the knob
     (`panel.css`).
   - Two hints let a setting bring its own color: `Field(color=…)`, which 114 fluid fields use to give their slider a
     Quasar color by name (`teal`, `purple`, `deep-orange`, … 15 names; `modules/flow/fluid_2d/fluid_settings.py`,
     `modules/flow/fluid_3d/fluid_settings.py`, `apps/hd_trio/flow/fluid_2d/fluid_settings.py`), and
     `Group(tint=…)`, which no app uses (two tests do).
   The brand colors are NiceGUI's defaults: `ui.colors` is never called (`process.py` sets only dark mode). The
   selected tab (`page.TabBar`, `ui.tabs`) shows by its text in the primary color (`active-color=primary`) and by
   Quasar's 2px underline (`.q-tab--active .q-tab__indicator`, `background: currentColor`); the `no-indicator` prop
   there does not hide it, since QTabs has no such prop (its indicator props are `indicator-color`,
   `narrow-indicator`, `switch-indicator`).

   The palette: the greys and borders of the Render tab mockup (`color_scheme_mockup.png` and `.html` in the project's
   files, `panel/`, not in the repository), and for every blue and every color that carries meaning GitHub's dark
   theme, Primer (`@primer/primitives` 11.10.0, `dark.css`, its functional tokens), used the way Primer uses them.
   Which Primer color serves which panel role is the plan's choice; the values are Primer's.

   | Role                               | Color                                                  |
   |------------------------------------|--------------------------------------------------------|
   | Page, header                       | `#121212`                                              |
   | Tab body, card                     | `#1d1d1d`                                              |
   | Inner box (list, group)            | `#181818`, border `#3a3a3a`                            |
   | Separator                          | `#333`                                                 |
   | Text, in a card, muted, faint, very faint | `#e8e8e8`, `#ccc`, `#9198a1` (`fgColor-muted`), `#888`, `#666` |
   | Accent: sliders, toggles, links, hint, Save | `#4493f8` (`fgColor-accent`)                  |
   | Selected tab                       | `#1f6feb` (`bgColor-accent-emphasis`), text `#fff` (`fgColor-onEmphasis`); other tabs `#9198a1`, no box |
   | Active row, item                   | `#388bfd1a` (`bgColor-accent-muted`)                   |
   | Buttons (arrows, fold)             | `#9ab`, disabled `#444`                                |
   | Dashed add, field border           | `#555`                                                 |
   | Switch track, knob                 | `#555`, `#ccc`                                         |
   | Radius: box, item, field           | 6px, 4px, 3px                                          |

   The colors that carry meaning, each in the strength Primer gives that use: a light is a filled label with white
   text (Primer's State label, `bgColor-*-emphasis` with `fgColor-onEmphasis`); a log line, a mark or a button keeps
   its text or line in the color (`fgColor-*`); no tints behind log lines.

   | Role                                   | Today                               | Primer dark              |
   |----------------------------------------|-------------------------------------|--------------------------|
   | Light: ok                              | `#21ba45` (positive)                | `#238636`, text `#fff`   |
   | Light: warning                         | `#f2c037` (warning)                 | `#9e6a03`, text `#fff`   |
   | Light: error                           | `#c10015` (negative)                | `#da3633`, text `#fff`   |
   | Light: not yet                         | `grey-8` `#616161`                  | `#656c76`, text `#fff`   |
   | Log warning, startup star, "shared from" mark | `#f59e0b`, `#f2c037`, `#ffa726` | `#d29922` (`fgColor-attention`) |
   | Log error, delete, exit                | `#ef4444`, `#c10015`                | `#f85149` (`fgColor-danger`) |
   | "Shares to" mark                       | `#26a69a`                           | `#4493f8` (`fgColor-accent`) |
   | Log DEBUG, INFO                        | `#888888`, `#ffffff`                | `#9198a1`, `#e8e8e8`     |
   | Log drawer handle, hover               | `#4af`                              | `#4493f8`                |
   | Knob track, body, pointer, editor      | `#424242`, `#4a4a4a`→`#1c1c1c`, `#e0e0e0`, `#2a2a2a` | `#3a3a3a`, `#3a3a3a`→`#181818`, `#e8e8e8`, `#181818` with border `#555` |
   | Shutdown overlay                       | `#e4e4e7`, `#a1a1aa`, `#71717a`, `#3f3f46` | text, muted, faint, border |

   Fix, one place: `static/panel.css` holds every color as a named variable on `:root` (`--poser-page`, `--poser-card`,
   `--poser-box`, `--poser-border`, `--poser-text`, …), and classes for the roles (`.poser-card`, `.poser-box`,
   `.poser-light-ok`, …). `process.py` sets Quasar's brand colors with `ui.colors` from those variables
   (`primary="var(--poser-accent)"`); NiceGUI's `colors.js` sets each one with `document.body.style.setProperty`, which
   takes a `var()` as it is (seen in the installed NiceGUI). Quasar holds one value per brand name, so a brand name
   carries one strength: `primary` is the accent, `positive`, `warning` and `negative` Primer's text colors
   (`#3fb950`, `#d29922`, `#f85149`: the startup star, delete, exit), and `secondary`, `accent` and `info` the accent,
   so no other hue comes in later. The lights take their filled colors from their classes, not from `color=…`
   (`VERDICT_COLORS` becomes the classes). Body text takes `--poser-text` through one rule in `panel.css`. Every call
   site uses a class, a variable or a brand name, never a hex or a grey class:
   - `DEPTH_BG` goes: a group is A2's group box; a layer list's row, the one card left, is `.poser-card` on the list's
     inner box; the path select's levels are inner boxes.
   - `.poser-layer-list` (from render A10, one rule in hex) takes `.poser-box`'s values from the variables.
   - The selected tab is a rounded block (4px) on `.q-tab--active`; `active-color` and `no-indicator` go and the
     underline is hidden, all in `panel.css`.
   - The active row takes `--poser-active-row` in place of the 15% `color-mix` of `--q-primary` (`controls.py`).
   - The log drawer and `panel.js` read the variables; the knob's gradient stops in `knob.js` set `stop-color` through
     `style` with `var()`, as an SVG attribute takes no `var()`.
   - The two hints go: `Field`'s `color` (its parameter, its place in `mirror._HINTS`, the two sliders in
     `controls.py` that read it, the 114 `color="…"` in the three fluid settings files; every slider takes the accent)
     and `Group`'s `tint` (its parameter, `mirror._GROUP_HINTS`, `page.card`'s tint, the two tests). Both are panel
     hints, never saved, so no settings file changes. SETTINGS.md loses them from its hint lists.
   - One color stays computed at its call site: `ColorControl`'s black or white text, by the luminance of the color
     it shows.
   No layout changes: only colors, borders and radii.

   Files: `modules/panel` (`static/panel.css`, `static/panel.js`, `process.py`, `page.py`, `controls.py`,
   `file_controls.py`, `log_drawer.py`, `knob.js`), `modules/settings` (`field.py`, `group.py`, `mirror.py`,
   `tests/test_mirror.py`, `tests/test_group_description.py`, SETTINGS.md), the three fluid settings files; PANEL.md
   gets a short section on the colors (the variables are the one place).
   Tests: a guard test in `modules/panel/tests` that no `.py` or `.js` file of the panel holds a hex color, a grey
   class or a `color=` other than a brand name outside `panel.css` (`ColorControl` allowed); the panel and settings
   tests, `modules/flow` and `apps/hd_trio` tests (hd_trio in `.venv-oakd`), the guard tests; the look by the user's eye
   in the app.

   Inferred: Quasar's components color themselves through classes that read the brand variables, so a `var()` there
   reaches them.

2. **A2 A group is a group box, not a card.** Built after A1, whose variables it uses.

   Problem today, seen in code: every group in a tab is a card (`page.card`): a full `ui.expansion` header row
   (`controls.card_row`) with its title in capitals, an expand/collapse-all button when it has children, the fold
   arrow, and its own depth background (`DEPTH_BG`). A group of one or two fields is then mostly header, and the
   nesting shows as five ever lighter greys, so small groups weigh more than what they hold. `page.card` also builds
   a layer list's rows (`page._layer_card` passes the row's arrows and remove button as its header).

   Fix, the textbook group box (HTML's `fieldset` with its `legend`), as in `group_box_mockup.png` and
   `group_box_mockup.html` in the project's files (`panel/`), not in the repository:
   - A group is a box: a thin `#3a3a3a` edge, 6px radius, the inner box's `#181818` behind it; its title small
     (12px, muted `#9198a1`) set in the box's top line, with the fold arrow (`#9ab`) beside it. No header row.
   - Folded, it is one thin line with its title. Each level of nesting is the same box inside the last; the edge
     shows the nesting, no grey per depth.
   - What the card carried stays on the box: the group's `description` as the title's tooltip, `poser-inactive`
     (greyed, locked), the access classes that hide it with the tab's toggles (`ACCESS_CLASS`), and its open state
     under the same key (`PanelState.card_open`), so no fold state is lost.
   - The per-group expand/collapse-all button goes; the tab row's expand/collapse-all (`TabBar.toggle_all`) still opens
     or folds every group of the tab.
   - A layer list's row stays a card (`card_row`, its arrows and remove button in its header): a row is an item of the
     list, not a group. A row with sub-groups keeps its expand/collapse-all button in its header; the sub-groups inside
     it are group boxes.
   - Code: `page.card` splits in two: `group_box` for a group (`_child_card`), and the card for a layer row
     (`_layer_card`). A `GroupBox` in `controls.py` (the box, its legend with title and arrow, `open()`, `close()`, a
     fold callback); `page.body` and `TabBar` hold boxes and cards where they held `ui.expansion`s (`expansions`,
     `toggle_all`). The fold is a class on the box (`.poser-group--folded`) set by its click on the server, as the
     expansion's is now, so `panel.js` is not touched.
   - Styles: `.poser-group`, its legend and the folded state in `static/panel.css`, on A1's variables.
   - Docs: PANEL.md, a short section on the group box (what a group, a layer row and the tab's expand-all are).
   - Tests: `python -m unittest discover -s modules/panel/tests -t .`, with a test that a group's open state is read
     and written under the card's key (`PanelState`); no panel test builds a page, so the look is the user's eye in the
     app.

Rules it touches:

- Prefer CSS over client-side JavaScript for styling (PANEL.md).
- CLAUDE.md Packages, code that does the same is written once: one palette, used by name; one group box at every level.
- CLAUDE.md Naming, a concept by one word everywhere: each color named after its role; a group's box is a "group box".
- CLAUDE.md API evolution, remove obsolete pathways: A1 (`Field`'s `color`, `Group`'s `tint`, `DEPTH_BG`).
