# Panel plan

What is to be built in `modules/panel`: the settings panel, its process and its link to the app ([PANEL.md](PANEL.md)).

## A. Settings off READWRITE

`Field.READWRITE` is deprecated (SETTINGS.md, Access), and two shared modules still declare it, so smile and hd_trio
log the deprecation warning for code that is not theirs; white_space logs it for 19 of its own. Each field's owner
decides its access.

A1. The face detector's `pitch_zero` (`modules/perception/face/settings.py`) is the user's: only smile's Calibrate,
the user's press, writes it (`face_finder._on_calibrate`), from the face in front of the camera. Make it `EDIT`.

A2. The similarity silhouette's `similarity_scale` (`modules/render/modules/pose/similarity_silhouette_layer.py`) has
two owners: the user sets it, and hd_trio's show states drive it (`render_states.set_similarity_scale`). Make
`similarity_scale` the user's `EDIT` setting; the show hands the layer its scale through a method, a runtime value and
no setting; the layer draws with the show's value when one is set, else the user's, and writes
`similarity_scale_used` (`DISPLAY`, `saved=False`, declared right after it) for the user to see; no code reads it.

A3. white_space's bypasses and dummy pose are the user's; make them `EDIT`:
- The oscillator's five and the strobe's four `*_bypass` (`apps/white_space/light/synth/oscillator.py`, `strobe.py`):
  only the user and their Bypass All press (`pose_instrument._bypass_all`, `_strobe_bypass_all`) write them.
- The dummy's nine joint angles and `pose` (`apps/white_space/pose/dummy.py`): the user, their pick of a saved pose
  (`_on_pose` loads its angles) and their Save (`_on_save` names it) write them. At startup the dummy sets `pose` to
  neutral and loads its angles over the settings file's (`Dummy.__init__`); that reset stays, so the ten fields get
  `saved=False` and white_space's settings files drop their keys.

## The rules it touches

- Settings connect the user and a component, not two components: A2
- A `Field.DISPLAY` value is for the user: its component writes it, and no code reads it: A2
