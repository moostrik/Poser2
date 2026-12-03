# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The look: colors and group boxes

2. **A2 A group is a group box, not a card.** On the palette of `static/panel.css` (PANEL.md, Colors).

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
   - Styles: `.poser-group`, its legend and the folded state in `static/panel.css`, on the palette's variables.
   - Docs: PANEL.md, a short section on the group box (what a group, a layer row and the tab's expand-all are).
   - Tests: `python -m unittest discover -s modules/panel/tests -t .`, with a test that a group's open state is read
     and written under the card's key (`PanelState`); no panel test builds a page, so the look is the user's eye in the
     app.

Rules it touches:

- CLAUDE.md Packages, code that does the same is written once: one group box at every level.
- CLAUDE.md Naming, a concept by one word everywhere: a group's box is a "group box".
