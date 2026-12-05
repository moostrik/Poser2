# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Settings off READWRITE

`Field.READWRITE` is deprecated (SETTINGS.md, Access), and the shared face detector still declares it, so smile logs
the deprecation warning for code that is not its own; white_space logs it for 19 of its own and smile for 2. Each
field's owner decides its access. The similarity silhouette's `similarity_scale` is hd_trio's (its plan, C3): hd_trio is
the only app that uses the layer, and its show drives the value.

A1. The face detector's `pitch_zero` (`modules/perception/face/settings.py`) is the user's: only smile's Calibrate,
the user's press, writes it (`face_finder._on_calibrate`), from the face in front of the camera. Make it `EDIT`.
Checked by the settings tests and smile's face tests.

A2. white_space's bypasses and dummy pose are the user's; make them `EDIT`:
- The oscillator's five and the strobe's four `*_bypass` (`apps/white_space/light/synth/oscillator.py`, `strobe.py`):
  only the user and their Bypass All press (`pose_instrument._bypass_all`, `_strobe_bypass_all`) write them.
- The dummy's nine joint angles and `pose` (`apps/white_space/pose/dummy.py`): the user, their pick of a saved pose
  (`_on_pose` loads its angles) and their Save (`_on_save` names it) write them. At startup the dummy sets `pose` to
  neutral and loads its angles over the settings file's (`Dummy.__init__`); that reset stays, so the ten fields get
  `saved=False` and white_space's setup settings files (`public.json`, `studio.json`) drop their keys.

Checked by white_space's tests, its settings-file tests among them.

A3. smile's two (`apps/smile`):
- The camera's `image` (`cam/settings.py`) is the user's: the code writes it only to repair a file gone from the folder
  (`Camera` listing the images) and, after a capture, to step to the next file when the user's `image_next` asks for
  it (`Camera.next_image`). Make it `EDIT`.
- The sequence's `flash_out` (`sequence/settings.py`) has two owners: the user sets it, and with `flash_out_auto` on the
  sequencer sets it from the generator's measured time (`Sequencer.calculate_flash_out_duration`), once per visitor.
  Keep `flash_out` the user's `EDIT` setting; the sequencer keeps Auto's duration itself, plays with it while Auto is
  on, else with the user's, and writes `flash_out_used` (`DISPLAY`, `saved=False`, declared right after it). The
  online page's flash-out (`online.py`) takes the sequencer's duration in use, not the setting.

Checked by smile's tests: the settings files, the camera, the sequencer and the online page.

A4. With no field left on it, `Access.READWRITE` goes: `Field.READWRITE`, the warning in `BaseSettings.initialize()`,
the panel's handling (`page.py` inputs, `controls.py` class) and their tests (`test_access`, `test_controls`), and its
paragraph in SETTINGS.md. It comes after A1–A3 and hd_trio's topic C.

## The rules it touches

- Settings connect the user and a component, not two components: A3
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: A3
- Code writes a user's setting only to follow the user's own act or to repair a value that cannot work; a value the
  code decides is a `Field.DISPLAY` beside it: A1–A3
- Remove obsolete pathways instead of leaving parallel legacy ones: A4
