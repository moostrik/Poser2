# The perception package's plan

What is not built in `modules/perception`, apart from the threads the app refactor moves
([REFACTOR_PLAN.md](../../REFACTOR_PLAN.md)). What is built is in [PERCEPTION.md](PERCEPTION.md), its times and how
the refactor's steps were checked in [TIMING.md](TIMING.md). **(deduction)** marks what is inferred.

## F. low_flow's mask from the camera

The goal is all perception on the camera, so low_flow can run on a simpler PC (Matthias, 2026-12-02). The probe of
YOLO26n-seg in YOLOv8n's place on the OAK4 is in TIMING.md, "Boxes and masks on the OAK4". Matthias's answer
(2026-12-02): low_flow's camera route takes its mask from YOLO26n-seg on the OAK4; its PC route
keeps the YOLO people finder and RVM, as the testing ground for hd_trio's PC pipeline. deep_flow needs no mask and keeps
YOLOv8n, whose boxes come 13 ms sooner **(seen, TIMING.md)**. Whether the mask's quality matters in the fluid is not
known: low_flow feeds the foreground into the fluid, which smears a soft edge **(deduction)**; a missing limb or an edge
that jumps between frames would show more **(deduction)**.

1. **The probe**, outside the repository, with the first probe's scripts (`F:\_scratch\seg_oak4\`), before anything is built.
   The first probe measured one player and single frames, not what decides the build: how far the mask's edge moves from frame
   to frame against RVM's on `20261201-210819_LowMeasure`, the frames where a limb is missing against RVM, and whether
   the device tracker's ids hold with YOLO26n-seg's boxes on `3_person_long` against YOLOv8n's (id switches, players
   lost). Done: TIMING.md, "low_flow's mask from the camera: the probe". Steps 2 to 4 wait for Matthias's own go.
2. **The camera.** YOLO26n-seg becomes an option of the camera's model chain beside YOLOv8n, compiled with the local
   modelconverter, its archive beside `PERSON_DETECTOR_ARCHIVE`. With it, each player's mask goes to the PC once, at
   640x512, beside the boxes and poses, with no PC step mid-chain. The device's parser runs no NMS on YOLO26 output,
   so duplicate boxes start a second track on one player **(seen, the probe)**: NMS runs on the camera, before the tracker.
3. **low_flow's camera route.** The mask comes through a guided filter on the PC's GPU, the color crop its guide, to the
   crop's size, in RVM's place; the camera setups no longer run RVM. The PC route is unchanged.
4. **The check.** low_flow `-sim` on `20261201-210819_LowMeasure`, once by each route, for Matthias to compare in the
   fluid; one run on `3_person_long` by the camera route. The numbers go into TIMING.md.

## Owed

- low_flow's camera route live on the OAK4, with a player.
- deep_flow's replay: its poses' way is new, and the plan's runs had none of it.
- The mask's edges at ratio 0.8 and the artifacts with the reset off, judged by eye in low_flow (Matthias).

## Open

- A better people finder than YOLOv8n on the camera: YOLO26n finds and keeps players better but brings poses 3 to 4 ms
  later (TIMING.md); YOLO26n without its mask head first (Matthias, 2026-12-02).
