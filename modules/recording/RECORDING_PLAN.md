# The recording plan

What is next for recording and -sim, in order. How it works is in [RECORDING.md](RECORDING.md); the apps' move to
the recorder is in [the refactor's plan](../../REFACTOR_PLAN.md). **(deduction)** marks what is inferred, **(site
fact)** what was told, **(seen)** what is read in the code.

The recorder in the other apps is in their plans: [hd_trio's](../../apps/hd_trio/HD_TRIO_PLAN.md) A1,
[white_space's](../../apps/white_space/WHITE_SPACE_PLAN.md) A1.

## A. A clip frame stamped with the origin it was sent on

A reader sleeps until its frame's moment, read from `PlayClock` with the origin as it then stands; a `catch_up` by
another reader moves the origin while it sleeps, and the hand-over then stamps the frame with `capture()` on the moved
origin, so the stamp lies the catch-up after the frame's send, after now when the catch-up is larger than the frame's
recorded latency **(seen)**. In white_space -sim on 2026-11-24 a returned clip frame was stamped 11.6 and 25.4 ms after
now, about 1 s into the play **(seen)**; that a catch-up made them is **(deduction)**.

- A1. `PlayClock` keeps the origin of each frame's last moment read (`moment`, `catch_up`), and `capture()` stamps the
  frame with it, so a frame's capture and its send come from one origin. A unit test: a frame whose moment is read,
  then a catch-up by another camera, is stamped with the origin it was read on.

## Rules it touches

- Fix a problem where it is made, not where it shows: A1
