# White Space — States
Twelve states played by the `StateMachine` (`apps/white_space/statemachine/`) on a `Sequencer`
([SEQUENCER.md](../../../modules/sequencer/SEQUENCER.md)). This document is the source of truth for the
installation's dramaturgy; the state classes in `statemachine/states.py` point here. Transition lists are in
**priority order**, matching each class's `outgoing()`. Timing tunables live in the `states` settings group; each
state returns its mix from `mix()`.

Vocabulary:

- **P** — the live player count: the LERP poses on the board (`LAYERS.md`, *Inputs*). Presence is the
  pose itself; the tracker ends a player, and so their pose, `tracker.lost_timeout` after their last detection
  (`statemachine/machine.py`)
- **min_players** — `states.min_players`, the players the state machine needs (`studio.json`: 2): that many alike hits
  in a row spin it up, fewer present end it, and END winds back to PLAY once they are back
- **in sync** — the most recent hits, within one round, whose poses are alike: every pair of them fully
  alike (`SIMILARITY.md`: the arm postures within `angle_tolerance` of each other) and every one fully out of
  neutral. `pose.hit_sync.hits` is how many in a row, `pose.hit_sync.distance` the largest distance between them in degrees; a
  hit that does not match restarts the count from itself at once. Only a pose at least `pose.hit_sync.min_age_seconds`
  old (its `Age`; `studio.json`: 2 s) has its hits recorded: a double or a false positive lives a moment, so
  its hits neither build nor break the streak, while the hit itself still starts the intro. `HitSync`
  (`pose/hit_sync.py`, a LERP step) records each hit's pose and writes the streak to the LERP group record
- **group sync** — the pipeline's gate on the group's similarity (`SIMILARITY.md`, *Group sync*): the group's level
  (`pose.similarity.group_sync.mode`: the least alike pair of all, or with one left out) over the band `on_at` / `off_at`,
  with hysteresis. The gate is a LERP step, written to the LERP group record every tick (`GroupSync`, also the
  panel's readout); the machine reads it off the board in PLAY, where its **hold** —
  built over `play_group_sync_seconds` while it holds, drained over `play_group_sync_release_seconds` by a
  break — is the sync end (S11) once full
- **neutral** — arms hanging: the arm joint furthest from neutral within
  `pose.arm_deviation_extractor.min_degrees` of it (`ArmDeviation` 0; 1 from `max_degrees`, linear between).
  For the hit sync it is a gate: a hit counts only fully out of neutral (`ArmDeviation` 1), so pings never
  spin the state machine up. On the `Similarity` feature it is a ramp: a pair is weighted by the deviation of its
  member closer to neutral (`pose/neutral_weight.py`), so a pose leaving neutral never jumps a level
- **bar** — one full playhead cycle, the content clock
- **hit** — the tick the playhead is closest to a player, once per pass (`Hit` on the LERP pose, stamped by
  `HitExtractor` in `pose/hit.py`, the one `PlayheadCrossing`): the tick a one-frame `beam_flash` lights, the
  instrument marks the player, and `HitSync` reads their pose. The playhead crosses each player once per round, so a round has one hit per
  player and the players hear each hit as that pose's sound
- **readout mode** — the fixture reads beam mode below 200 rpm and projection mode at or above, switching
  on receipt of the *commanded* rpm (see `CALIBRATION.md` *Two modes, two offsets*). A spin-up is in
  projection mode from its first packet; a wind-down is in beam mode from its first packet.
- **playhead lock** — the playhead tracks the measured rotation at BEAM (`Playhead.is_locked`). At boot
  that is the first trustworthy measurement. After a spin-down from PROJECTION it re-locks on a reading
  within tolerance of `beam_rpm` whose last pulse is current: being under the 200 rpm sensor ceiling is
  not enough, and the reading left from before the spin-up is older than its own period and does not count.
- **projecting** — PROJECTION is commanded and the sensor has been silent for 2.5 ceiling periods, so the
  bar spins fast enough for the projection to show (`Playhead.is_projecting`). Distinct from
  *projection mode*, the fixture's readout, which switches on the commanded rpm.
- **DIM** — the dimmed line level, `states.dim_level`; **BRIGHT** is the line at full.

What **in sync** means in degrees, the settings behind it and how they depend on each other:
`SIMILARITY.md`.

## Summary

| #   | State      | P                 | Duration                        | Motor      | White                              | Blue                 | Pose sound | Secondary sound               |
|-----|------------|-------------------|---------------------------------|------------|------------------------------------|----------------------|------------|-------------------------------|
| S0  | OFF        | —                 | until unpinned and locked       | BEAM       | none                               | none                 | no         | none                          |
| S1  | OFF_IDLE   | —                 | `off_idle_bars`                 | BEAM       | dark → BRIGHT line                 | none → sound visuals | no         | none → soundscape             |
| S2  | IDLE       | 0                 | ∞, or until hit                 | BEAM       | BRIGHT line                        | sound visuals        | no         | soundscape                    |
| S3  | IDLE_INTRO | > 0               | until hit                       | BEAM       | BRIGHT line                        | sound visuals        | before hit | soundscape + anticipatory cue |
| S4  | INTRO      | > 0               | ∞                               | BEAM       | DIM line + flash on hit            | none                 | yes        | none                          |
| S5  | INTRO_IDLE | 0                 | `intro_idle_bars`, or until hit | BEAM       | DIM → BRIGHT line                  | none → sound visuals | no         | none → soundscape             |
| S6  | INTRO_PLAY | ≥ min_players     | `spin_up_seconds`               | PROJECTION | dark → instrument + playhead       | none → instrument    | yes        | enhance spin-up chaos         |
| S7  | PLAY       | ≥ min_players     | ∞, or the sync hold built       | PROJECTION | instrument + playhead              | instrument           | yes        | enhance spin                  |
| S8  | END        | < min_players     | `end_bars`, both ways           | PROJECTION | instrument + playhead → full white | instrument → none    | open       | enhance spin → none           |
| S9  | END_INTRO  | < min_players, >0 | `spin_down_seconds`, then lock  | BEAM       | wall → DIM line                    | none                 | open       | open                          |
| S10 | END_IDLE   | 0                 | `spin_down_seconds`, then lock  | BEAM       | wall → BRIGHT line                 | none → sound visuals | open       | open                          |
| S11 | PLAY_INTRO | ≥ min_players     | `spin_down_seconds`, then lock  | BEAM       | wall → DIM line                    | none                 | open       | open                          |

Durations name settings in the `states` group; `studio.json` sets `off_idle_bars` 1, `intro_idle_bars` 2,
`spin_up_seconds` 14, `end_bars` 8 and `spin_down_seconds` 6. S7 ends on its own once its group-sync hold
has built over `play_group_sync_seconds` (20; 0 never), breaks draining it over
`play_group_sync_release_seconds` (5), and S4 reached from S11 arms only after the hits have been out of
sync for `intro_grace_seconds` (20). `open` cells are listed under *Open*. The
P column is the state machine's stand-alone run; in session mode S6 is entered with any P > 0 and S7 and S8 run on time
whatever the count (see below).

## Transition graph

```mermaid
stateDiagram-v2
    %% box labels
    OFF        : S0 OFF
    OFF_IDLE   : S1 OFF_IDLE
    IDLE       : S2 IDLE
    IDLE_INTRO : S3 IDLE_INTRO
    INTRO      : S4 INTRO
    INTRO_IDLE : S5 INTRO_IDLE
    INTRO_PLAY : S6 INTRO_PLAY
    PLAY       : S7 PLAY
    END        : S8 END
    END_INTRO  : S9 END_INTRO
    END_IDLE   : S10 END_IDLE
    PLAY_INTRO : S11 PLAY_INTRO

    %% transitions, grouped by source state
    [*]        --> OFF

    OFF        --> OFF_IDLE   : blackout released, playhead locked

    OFF_IDLE   --> INTRO      : light hits a player
    OFF_IDLE   --> IDLE       : fade-in done

    IDLE       --> INTRO      : light hits a player
    IDLE       --> IDLE_INTRO : someone enters (P > 0)

    IDLE_INTRO --> INTRO      : light hits a player
    IDLE_INTRO --> INTRO_IDLE : everyone left (P == 0)

    INTRO      --> INTRO_IDLE : everyone left (P == 0)
    INTRO      --> INTRO_PLAY : hits in sync (P ≥ min_players)

    INTRO_IDLE --> INTRO      : light hits a player
    INTRO_IDLE --> IDLE       : fade-back done

    INTRO_PLAY --> PLAY       : spin-up done

    PLAY       --> END        : too few players (P < min_players)
    PLAY       --> PLAY_INTRO : group sync held (play_group_sync_seconds)

    END        --> PLAY       : players back (P ≥ min_players), wound back
    END        --> END_INTRO  : wound down, players remain (P > 0)
    END        --> END_IDLE   : wound down, room empty (P == 0)

    END_INTRO  --> INTRO      : fade done, playhead locked
    END_IDLE   --> IDLE       : fade done, playhead locked

    PLAY_INTRO --> INTRO      : fade done, playhead locked
```

The graph is the state machine's stand-alone run; the exact conditions and their settings are in each state's
*Transitions* list.

**A hit starts the intro, from every lit idle state.** S1 OFF_IDLE, S2 IDLE, S3 IDLE_INTRO and S5
INTRO_IDLE each take the hit first, above their own timed or count condition: in all four the
searchlight is the visible sweep and the playhead is locked, so the hit is an event the player sees
land on them, and waiting a bar for the next pass would read as the light ignoring them. The
exclusions follow from the same sentence. **S0 OFF** is not idle, it is off — dark and possibly
blackout-pinned. **S9 END_INTRO / S10 END_IDLE / S11 PLAY_INTRO** are the wind-downs: the wall of white
is still up and the playhead is not yet locked — they exit *on* that lock — so a crossing there is a
number, not something anyone can see.

The machine always **boots into OFF** — dark, motor at BEAM — and wakes through OFF_IDLE by itself once
the playhead has locked, so power-on is the same wake as a blackout release. The persisted
`manual.select` is only the goto target, entered on `goto`, never at start. Nothing else in the settings file
is forced: a saved `manual.hold` or `blackout` comes back as saved, and holds OFF until released. **OFF (S0)** is also
entered from any state by pinning `blackout` (an operator input, so it is not drawn as an edge above), and
leaves by condition like any other state — through OFF_IDLE, once neither the pin nor a missing lock
holds it. In **session mode** the two open-ended states run on time: INTRO spins up after `session.intro_seconds`
with anyone present, PLAY runs `session.play_seconds` whatever the count, and END only winds down (no
return to PLAY), so a session always concludes.

**Boot — the app starts as the startup settings file says, and forces nothing.** A settings file is written only by
Save or Save As in the panel, so a saved state is one an operator chose; the app cannot tell a power cycle
from a launch, so every start is the same start. What keeps the motor from powering on into PROJECTION:

1. **State machine**: always boots into OFF (dark, motor BEAM) and wakes through OFF_IDLE only once the
   playhead has locked; the persisted `select` is the goto target and is not entered at start
   (`statemachine/machine.py`; `test_startup_ignores_persisted_select`, `test_boot_waits_for_the_lock`).
2. **Motor**: there is no manual mode field — the arbitration is debug > machine command > **STOPPED**, so
   before the machine's first tick (or with the machine disabled) nothing spins (`light/motor.py`
   `_target_mode`; `test_boot_without_command_is_stopped`).
3. **The site settings file**: saved with the debug select OFF and the dummy off. A projection layer saved as
   selected comes back selected and spins the fixture up at power-on; the Conductor warns about it in the log
   (`light/conductor.py`; `test_a_saved_debug_selection_comes_back_as_saved`), it does not reset it.
4. **A simulated motor never reaches the fixture**: while `light.motor_simulate` is on the light sender sends
   nothing, no rpm and no pixels, read live (`inout/osc_light_sender.py`). The desk settings file is saved with it
   on, with the debug layer, the dummy and any hold as wanted, and set as the startup settings file.

On top of these, `osc_light` holds the commanded rpm at 0 for `startup_delay` seconds after connecting,
giving the motor controller one clean 0 → target edge. The firmware acts on the rpm only when it changes,
and its packet watchdog stops the motor without recording that stop — so after any send silence long
enough that the watchdog may have fired (leaving motor simulation, a host stall), the sender repeats the
hold for `resync_hold` seconds; a stopped motor would otherwise never restart
(`inout/osc_light_sender.py` `FixtureSpeedLatch`). With the site settings file, PROJECTION is reachable only
through an explicit runtime action: the state machine's own sync into INTRO_PLAY, an operator goto to a PROJECTION
state, or selecting a projection layer in the debug select.

**Hardware failsafe**: if the machine does not rotate, it turns the lights off **(site fact)**, so a
stalled spin-down cannot strand bright lights on a stationary bar. A sensor failure on a machine that is
still spinning can hold a state (S9–S11 waiting for the lock); that is an operator-intervention case
(`goto` or the debug select), not a safety one. A debug layer soloed during S9–S11 also holds it: the
`beam_wind_down` fade pauses while the layer is not drawn (`LAYERS.md`, *beam_wind_down*).

**Shutdown**: a clean quit ends with an explicit **blackout from each sender**. The light sender sends
rpm 0, an all-zero frame and rpm 0 again, so the fixture goes dark and decelerates at once; the sound
sender sends its zeroed bundle (`/global/state` −1). The firmware's Ethernet watchdog (packet silence →
motor stop and blank after several revolutions) covers only the crash path, where `stop()` never runs.

## Layers

Each state composes its **mix**: a weighted list of layers, returned every tick (`p` = the state's
progress; weights may differ per channel). The layers' modes, inputs and settings are indexed in
`LAYERS.md` (*Index — show layers*). The playhead is `beam_playhead` in beam mode and the pose instrument's
marker in projection mode, since the light data protocol differs between the two. Debug layers are never in a state's
mix; they are reached through the `light.debug` select, and OFF there returns the state machine where it would
have been (see `LAYERS.md`).

---

## S0 — OFF

The installation is off: dark and silent. An operational state, not a beat of the state machine's run — end of day, before
opening, and the state the machine boots into. On the wire, `/global/state` 0 means off.

The rotor keeps sweeping at BEAM: OFF is "dark and silent", not "powered down". Stopping would silence the
fall sensor and unlock the playhead, so waking would need a full re-acquire; sweeping keeps the content
clock locked and the wake instant. Quitting the app is the true stop.

Two things can hold it, and the exit waits for both to clear: the operator's pin (`blackout`) and the
physics (the playhead not yet locked at BEAM — at boot the motor comes up from a standstill and needs a few
revolutions to lock). After a blackout the lock is already there, so the wake starts at once.

- **Players**: — (ignored) · **Duration**: as long as `blackout` is pinned or the playhead is
  unlocked · **Motor**: BEAM
- **Transitions**: **in** — boot; or pinning `states.blackout`, the machine's highest-priority input: from
  any state, beating `hold` and `goto`. **out** — `blackout` released *and* playhead lock → S1 OFF_IDLE. A
  silent sensor holds it dark — the operator `goto` case, as for S9–S11.
- **Mix**: empty — the bar is turning and the fixture is in beam mode, so darkness comes from the mix alone
- **White / Blue**: none
- **Pose sound / Secondary sound**: no

## S1 — OFF_IDLE

The wake, at boot and after a blackout alike. OFF has let go (blackout released, playhead locked), so over
`off_idle_bars` the searchlight and the soundscape fade up out of the dark into IDLE's look. The sweep is already
running and locked underneath; only the light returns.

With people present but not yet hit the fade lands in IDLE and moves straight on to IDLE_INTRO — the
identical look, so seamless — to wait for the sweep: the room is re-introduced by the light rather than
dropped into the middle of INTRO.

- **Players**: — (either way) · **Duration**: `off_idle_bars` · **Motor**: BEAM
- **Transitions**
  1. hit → S4 INTRO
  2. fade complete → S2 IDLE
- **Mix**: `beam_playhead` and `beam_blue_sound`, both eased 0 → 1 over the bar
- **White**: fade dark → BRIGHT line · **Blue**: fade-in sound visuals
- **Pose sound**: no · **Secondary sound**: fade-in soundscape

## S2 — IDLE

The white searchlight (playhead) spins slowly through the empty space, supported by an atmospheric
soundscape that evokes curiosity and plays on both blue beam lights.

- **Players**: 0 · **Duration**: ∞, or until hit · **Motor**: BEAM
- **Transitions**
  1. hit → S4 INTRO
  2. P > 0 → S3 IDLE_INTRO
- **Mix**: `beam_playhead` 1.0 · `beam_blue_sound` 1.0
- **White**: BRIGHT line — `beam_playhead` full
- **Blue**: sound visuals — `beam_blue_sound`
- **Pose sound**: no
- **Secondary sound**: SEARCHLIGHT soundscape

## S3 — IDLE_INTRO

Someone has entered. The searchlight keeps sweeping at full brightness, but the sound is already stirring:
the pose instrument starts a little *before* the actual hit — this anticipation is the reason the state
exists. When the bright beam strikes the player the intro begins: the line snaps to dim and the soundscape
stops.

- **Players**: > 0 · **Duration**: until hit · **Motor**: BEAM
- **Transitions**
  1. hit by light → S4 INTRO
  2. P == 0 → S5 INTRO_IDLE *(the player left before being hit; INTRO_IDLE ramps from its entry
     brightness, so the pass-through causes no dip)*
- **Mix**: `beam_playhead` 1.0 · `beam_blue_sound` 1.0
- **White**: BRIGHT line — `beam_playhead` full
- **Blue**: sound visuals — `beam_blue_sound`
- **Pose sound**: yes — deliberately audible before the hit (the anticipation)
- **Secondary sound**: SEARCHLIGHT + anticipatory cue building toward the hit

## S4 — INTRO

The pose instrument is introduced. Neutral poses give a glass ping; arms raised gives a heavy bass; all
other arm positions give unique sounds. The dim playhead flashes bright as it crosses each player, and each
crossing is a hit the players hear as that pose's sound: the state machine advances when they have heard the same
sound `min_players` times in a row.

- **Players**: > 0 · **Duration**: ∞ · **Motor**: BEAM
- **Transitions**
  1. P == 0 → S5 INTRO_IDLE
  2. armed, `pose.hit_sync.hits` ≥ min_players (the last min_players hits **in sync**, *Vocabulary*) and P ≥ min_players →
     S6 INTRO_PLAY. A neutral hit is alike to nothing, so pings never spin the state machine up; a hit that does not
     match restarts the count at once, a hit on a pose younger than `pose.hit_sync.min_age_seconds` is not recorded
     (*Vocabulary*: in sync), and the count is visible on the panel as it builds. Entered from
     S11 PLAY_INTRO the intro is **disarmed**: the room is still posing, so it arms only once the streak has
     stayed under min_players for `intro_grace_seconds` without a break (a streak reaching min_players
     restarts the wait). From every other state it is armed on entry, so the first alike hits count
  3. session: elapsed ≥ `session.intro_seconds` → S6 INTRO_PLAY *(checked after P == 0, so an empty room
     never spins up)*
- **Mix**: `beam_playhead` DIM · `beam_flash` 1.0 (reset on entry)
- **White**: DIM line + BRIGHT flash on hit
- **Blue**: none
- **Pose sound**: yes (only sound)
- **Secondary sound**: none
- **Progress** (OSC `/global/state/progress`): 1; after S11, the grace as it is waited out (0 → 1), then 1

## S5 — INTRO_IDLE

The players have left mid-intro. Over `intro_idle_bars` the dim line fades back to the bright searchlight and
the soundscape fades back in.

- **Players**: 0 · **Duration**: `intro_idle_bars`, or until hit · **Motor**: BEAM
- **Transitions**
  1. hit → S4 INTRO
  2. bars ≥ `intro_idle_bars` → S2 IDLE
- **Mix**: `beam_playhead` ramp(entry level → 1.0) · `beam_blue_sound` ramp(entry level → 1.0)
- **White**: fade DIM → BRIGHT, from wherever the beam light was on entry — no dip
- **Blue**: fade-in sound visuals, also from the entry level (0 arriving from INTRO, already 1.0 on the
  IDLE_INTRO pass-through — no blink)
- **Pose sound**: no
- **Secondary sound**: fade-in SOUNDSCAPE

## S6 — INTRO_PLAY

The players have synced their poses: the machine spins up. The pose instrument takes over from the
line during the spin-up, and the sound enhances the accelerating chaos.

- **Players**: ≥ min_players (session: > 0) · **Duration**: spin-up (`spin_up_seconds`) · **Motor**: PROJECTION
- **Transitions**
  1. elapsed ≥ `spin_up_seconds` → S7 PLAY *(stands in for "at motor top speed": the sensor is blind above
     200 rpm, so time approximates it)*
- **Mix**: `beam_playhead` DIM until **projecting**, then `pose_instrument` white 1.0 (hard) / blue
  ease-in — per-channel weights. `pose_instrument` is reset on entry, so each
  cycle of the state machine starts a fresh instrument; PLAY does not reset it, because END's wind-back re-enters PLAY with
  the running instrument.
- **White**: dark until projecting — the fixture is in projection mode from the first packet, so the
  `beam_playhead` beam light in the mix is not read. Once projecting, the instrument and the playhead line
  snap in (a hard mix); the spin-up through the ceiling is fast, so this is near entry.
- **Blue**: pose instrument **eases in** from projecting over the remaining spin-up, reaching 1.0 at the
  PLAY hand-off
- **Pose sound**: yes (effect?)
- **Secondary sound**: ENHANCE spin-up chaos

## S7 — PLAY

The players play the instrument, creating music and light patterns. The space between players
holding the same pose fills with light. Holding **group sync** (*Vocabulary*) is how the players end it:
once its hold has built over `play_group_sync_seconds` the machine spins down to the intro (S11).

- **Players**: ≥ min_players (session: any) · **Duration**: ∞, or until the group-sync hold has built
  (session: `session.play_seconds`) · **Motor**: PROJECTION
- **Transitions**
  1. stand-alone: P < min_players → S8 END
  2. stand-alone: the group-sync hold is full → S11 PLAY_INTRO. The hold builds over `play_group_sync_seconds`
     while group sync holds and drains over `play_group_sync_release_seconds` while it does not, so a short
     break costs seconds, not the hold (release 0: a break restarts it at once); 0 disables the exit.
     Checked after the count, so a room losing a player ends through S8 even in sync
  3. session: elapsed ≥ `session.play_seconds` → S8 END *(the count is not checked: a session plays out
     its time)*
- **Mix**: `pose_instrument` 1.0
- **White**: the pose instrument — patterns per pose plus the sync strobe at group sync — and
  the playhead line at full white
- **Blue**: pose instrument (`pose_instrument`'s blue)
- **Pose sound**: yes
- **Secondary sound**: ENHANCE spin
- **Progress** (OSC `/global/state/progress`): the group-sync hold, 0 → 1

## S8 — END

Fewer than the min_players remain: the machine begins its end. Over `end_bars` the light crosses to full
white and the sound reflects it. If players return, the white winds back and PLAY resumes — the ramp
runs both ways, never jumping, and at p = 0 the mix equals PLAY's, so the hand-over back is seamless.

- **Players**: < min_players · **Duration**: `end_bars` bars, bidirectional · **Motor**: PROJECTION
- **Transitions**
  1. wound down (p ≥ 1) and P > 0 → S9 END_INTRO
  2. wound down (p ≥ 1) and P == 0 → S10 END_IDLE
  3. wound back (p ≤ 0) and P ≥ min_players → S7 PLAY *(stand-alone only; in session mode the wind-back is disabled
     so a session always concludes)*
- **Mix**: `pose_instrument` 1−p · `flood` ease-out(p)
- **White**: instrument and playhead line fade as the flood crosses to full white
- **Blue**: fades out with the instrument — `pose_instrument` is the only blue source, so one ramp crosses
  the white to full and fades the blue out together
- **Pose sound**: DISTORTION? (based on progress)
- **Secondary sound**: fade out enhanced spin + DISTORTION? (based on progress)

## S9 — END_INTRO

Players remain, so the machine returns to the intro: the wall of white **fades away during the
spin-down**, revealing the dim playhead line underneath. The fade is timed; the state hands over once it
is complete and the playhead lock holds, because the landing state needs a live playhead.

The fade lives in the `beam_wind_down` layer, not in the mix weights (see `LAYERS.md` *beam_wind_down*).
It is timed rather than driven by the measured deceleration because the sensor is silent above 200 rpm;
`states.spin_down_seconds`, beside `spin_up_seconds`, is tuned by hand to the physical spin-down.

- **Players**: < min_players, > 0 · **Duration**: the spin-down (fade complete, then the lock) · **Motor**: BEAM
- **Transitions**
  1. fade complete (`progress` ≥ 1) and playhead lock → S4 INTRO
- **Mix**: `beam_wind_down` 1.0 · `beam_playhead` DIM — **constant weights**; the dynamics live inside
  `beam_wind_down` (reset on entry). The dim line sits underneath from the start and is *revealed* as the
  wall dies, so there is no splice and no seam into INTRO (the front sums past full and clips until the
  wall drops away; monotonic to DIM)
- **White**: both white beam lights fade BRIGHT → gone over `spin_down_seconds`; the front lands on the dim line
  underneath, the back goes out
- **Blue**: none
- **Pose sound**: fade out distortion?
- **Secondary sound**: fade out distortion?
- **Progress** (OSC `/global/state/progress`): the layer's own fade readout (0 = full wall, 1 = gone), so the
  sound-side distortion fade rides the actual fade

## S10 — END_IDLE

The space is empty: the wall of white fades away during the spin-down, revealing the bright searchlight
line; the distortion disappears and the searchlight soundscape returns with it. The same engine as S9 —
`beam_wind_down` owns the timed fade, and the state hands over once it is complete and the playhead lock
holds — landing on the BRIGHT line instead of the dim one.

- **Players**: 0 · **Duration**: the spin-down (fade complete, then the lock) · **Motor**: BEAM
- **Transitions**
  1. fade complete (`progress` ≥ 1) and playhead lock → S2 IDLE
- **Mix**: `beam_wind_down` 1.0 · `beam_playhead` 1.0 · `beam_blue_sound` p — the line at constant full
  underneath the dying wall (the front beam light clips at full throughout: constant BRIGHT, no seam into IDLE);
  the sound visuals fade in on p = the layer's fade readout
- **White**: stays BRIGHT — the front is at full the whole way, while the back beam light rides the wall down and
  goes out over `spin_down_seconds`
- **Blue**: sound visuals fade in with the wall's fade
- **Pose sound**: fade out distortion?
- **Secondary sound**: fade out distortion?
- **Progress** (OSC `/global/state/progress`): the layer's own fade readout, so the sound-side fades ride the
  actual fade

## S11 — PLAY_INTRO

The sync end: the players' group sync has built the hold (S7), and the machine spins down to the intro
under the sync strobe. The same engine as S9 — the wall owns the timed fade over
`spin_down_seconds`, the dim line sits underneath and is revealed, and the state hands over once the fade
is complete and the playhead lock holds — but the wall is `beam_sync_wind_down`, the **strobing wall**
(`LAYERS.md`, *beam_wind_down*). BEAM is commanded at once and the fixture reads beam mode from the first
packet, so the instrument's picture gives way to the wall in one frame, and the sync strobe carries
across: on the beam lights, on the strobes' shared tick grid at the top rung, in the instrument's mode
(`pose_instrument.sync_strobe.mode`: INVERT swaps the wall to the blue beam lights, BLACK blanks it), until the fade has
taken the wall. The instrument is reset on entry: it is done until S6 starts the next one (the gate is the
pipeline's and keeps reading the room; PLAY's hold starts fresh at its next entry). The intro it lands in is disarmed (S4): the room is still posing, and the
state machine spins up again only once the hits have been out of sync for `intro_grace_seconds`.

- **Players**: ≥ min_players · **Duration**: the spin-down (fade complete, then the lock) · **Motor**: BEAM
- **Transitions**
  1. fade complete (`progress` ≥ 1) and playhead lock → S4 INTRO
- **Mix**: `beam_sync_wind_down` 1.0 · `beam_playhead` DIM — S9's mix with the strobing wall;
  `beam_sync_wind_down` and `pose_instrument` reset on entry
- **White**: the wall from the first packet, both beam lights fading to gone over `spin_down_seconds`, off on
  strobe frames; the front lands on the dim line underneath, which does not strobe
- **Blue**: the wall on strobe frames (INVERT), fading with the white; none in BLACK
- **Pose sound**: open
- **Secondary sound**: open
- **Progress** (OSC `/global/state/progress`): the layer's own fade readout, as S9's. `/global/sync` is 0:
  the strobe is carried in light only (`SOUND.md`)

---

## Open

- **S3**: the anticipatory cue's design (Max side)
- **S6**: the "(effect?)" on pose sound (Max side)
- **S6**: whether to draw a line in the projection while it is still dark during the spin-up
- **S7**: an inactivity exit — "no action for x bars → END", with an action-gated wind-back in END to
  match; left out to keep the graph simple
- **S8–S10**: the distortion treatment (Max side); `/global/state/progress` is the ramp that drives it
- **S11**: the sound treatment (Max side); `/global/state` 11 is new to the patch
