# smile's plan

What is next for smile, the app in [SMILE.md](SMILE.md); what spans the apps is in the
[refactor's plan](../../REFACTOR_PLAN.md).

The new smile goes on location. The Mako, the lights and the sphere are on site; the site PC runs the old smile.
A new PC is installed as the root README's "New PC" says (`scripts\install.bat <app>`); smile's site folder, what git
does not bring, is on the scratch disk, `F:\_scratch\SMILE`.

## B. Install on site

- B1 No app runs. The old smile (not a Poser2 checkout) stays where it is, untouched, until C1 passes; its entry in
  the Startup folder is taken out. Git by hand if the PC has none; `git clone` of the branch into
  `C:\Developer\Poser2`, `git lfs pull`;
  `scripts\install.bat smile --startup` (the PC part, `.venv`, the face detector's engines for the site's GPU);
  `apps\smile\scripts\install.bat --from F:\_scratch\SMILE` (the scratch disk): ComfyUI, its models, the token and
  the photos in place, the smoke test passes; the log says `Face detector: … ready (TRT)`.

## C. Checks on site

- C1 The README's ON SITE CHECKS, each one; a check that passes gets its date there. Then the struck-through
  install steps in the root README and smile's README are deleted.

## Open questions

## The rules it touches

- `.claude/rules/docs.md`, each fact in one place: C1 (the struck lines go)
- `.claude/rules/smile.md`, README.md current (on-site checks): C1
