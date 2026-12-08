# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. The next viewport is a normal viewport

Mockup: viewports_tab_mockup_v3.png.

1. **The next viewport shows as itself, empty.** The first empty viewport after the used ones is drawn as a separate
   "New viewport · drag a layer here" box: dashed edge, its legend floated inside, no number (`poser-layer-group--new`).
   It becomes the normal viewport group box with its own name ("Viewport 2"), eye and x, like the others; its body
   holds one dashed 40 px drop row reading "drag a layer here" in the muted grey, which takes a dropped chip or
   layer and goes once the viewport holds a layer. The `poser-layer-group--new` look (dashed group edge, floated
   legend, hidden number) goes; nothing about it is placed or drawn differently from the other viewports.

Checks: panel tests (test_page: the empty viewport has its name, eye and a drop row; a dropped chip lands in it),
pyright; his eye.

Documents: PANEL.md (layer lists).

Rules: none touched.
