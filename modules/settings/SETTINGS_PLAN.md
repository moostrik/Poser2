# Settings plan

Topic B of `modules/settings/SETTINGS_PLAN.md`. Counts and lines are from the PC at 648d9539 (topic A files by tab 924c0820, render A10 ce229928 in): every app's root is `Settings` with `setup = Group(SetupSettings)`, flow is a tab of `setup` with its own files.

## B. One owner per value

Each value is declared once, at its owner. A count that sizes a component (`num_cams`, `max_players`) reaches it through its constructor; every other value (rates, live values, buttons) is shared by the owner straight to the parts that use it, by a path into its own subtree. The wiring stays in each app's `settings.py`.

- B3. **Counts by constructor**, module by module. Ten module settings classes hold a count as a setting, shared in from each app, though a count sizes the component and cannot change after startup (CLAUDE.md Composition): `num_cams` in the recorder and the player; `max_players` in OSC sound, the perception pose and segmentation settings, the crop extractor, the posture similarity, the window similarity, the window correlation and the similarity silhouette layer. Each loses the field and takes the count in its constructor; in the same commit every app's call site passes it and every app's `share=[…]` into that module drops it (else `validate_wiring` raises at startup), and the module tests that build these settings with a count (8 places in recording, inference and pose) change. Check: each touched package's tests, each app's tests, pyright.
- B4. **deep_flow.** One camera frame rate is `input_fps` on `setup`, `fps` on the camera group and `frequency` on the pose group, with more copies in the recorder, the simulator and the interpolators (`num_cams` on `Oak4Group` and `SetupSettings`, `max_players` on `PerceptionGroup` and `SetupSettings`, `input_fps` on `FlowSettings` and `SetupSettings`; 8 share entries). Every share of `input_fps` and the live values (`output_frequency`, `stage`) goes straight from its owner to the parts by path; the copies in between go. Every settings file of the app is loaded before and after by a test in `apps/deep_flow/tests` that compares the values, so no tuned value falls back to its default (a shared field is saved only by its owner, so a key moves only where an owner moves). Check: that test, the app's tests, pyright, a 30 s `-sim` start (the tree builds, the panel shows each value once).
- B5. **low_flow.** As B4 (the three on seven classes, 12 share entries).
- B6. **white_space.** As B4 (`num_cams` on four classes, `max_players` on six, 14 share entries; live values among them `light_rate`, `spin_down_seconds`, `flood_light`, `auto_exposure`).

B1 to B3 change shared code, so hd_trio and smile change with them; hd_trio's own shares follow the system in its rebuild. smile has no fixed shares and its buttons go to direct children, so it has no step.

## Rules it touches

- CLAUDE.md Composition: "Pass collaborators and fixed structure (counts known at startup) through constructors; tunable values come from settings"
- CLAUDE.md Settings: "Settings connect the user and a component, not two components"
- `.claude/rules/panels.md`: "A panel holds the settings of its classes, a group each, in the order of its pipeline or execution"
