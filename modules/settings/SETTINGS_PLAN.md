# Settings plan

Topic B of `modules/settings/SETTINGS_PLAN.md`. Counts and lines are from the PC at 648d9539 (topic A files by tab 924c0820, render A10 ce229928 in): every app's root is `Settings` with `setup = Group(SetupSettings)`, flow is a tab of `setup` with its own files.

## B. One owner per value

Each value is declared once, at its owner. A count that sizes a component (`num_cams`, `max_players`) reaches it through its constructor; every other value (rates, live values, buttons) is shared by the owner straight to the parts that use it, by a path into its own subtree. The wiring stays in each app's `settings.py`.

- B5. **low_flow.** `num_cams`, `max_players` and `input_fps` on seven classes, 12 share entries. Every share of `input_fps` and the live values goes straight from its owner to the parts that use it by path, and the copies in between go; a test in the app's `tests` loads each settings file and checks it gives back every value it holds (as deep_flow's `test_every_file_keeps_its_values`), run on the code before the change and after. Check: that test, the app's tests, pyright, a 30 s `-sim` start (the tree builds, the panel's mirror shows each value at its owner and the parts that use it).
- B6. **white_space.** `num_cams` on four classes, `max_players` on six, 14 share entries; live values among them `light_rate`, `spin_down_seconds`, `flood_light`, `auto_exposure`. Every share of `input_fps` and the live values goes straight from its owner to the parts that use it by path, and the copies in between go; a test in the app's `tests` loads each settings file and checks it gives back every value it holds (as deep_flow's `test_every_file_keeps_its_values`), run on the code before the change and after. Check: that test, the app's tests, pyright, a 30 s `-sim` start (the tree builds, the panel's mirror shows each value at its owner and the parts that use it).

B1 to B3 change shared code, so hd_trio and smile change with them; hd_trio's own shares follow the system in its rebuild. smile has no fixed shares and its buttons go to direct children, so it has no step.

## Rules it touches

- CLAUDE.md Composition: "Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings"
- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- `.claude/rules/panels.md`: "A panel holds the settings of its classes, a group each, in the order of its pipeline or execution"
