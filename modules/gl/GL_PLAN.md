# GL plan

## Findings to look into

Samplers with no texture bound at a draw or dispatch, seen by the -sim binding probe before and after H1; no fix
designed.

- `LucasKanadeTile.estimate` (deep_flow, unit 2): at the coarsest level `estimate` is None and unit 2 gets texture 0;
  the shader reads it only under `has_estimate` (seen: `lucas_kanade_tile.py`, `.comp`). Harmless, as the motion
  thread meant it.
- `AdvectFaces3D.uPred` (deep_flow, unit 8): the MacCormack predictor, bound only when one is given; the shader reads
  it only in mode 2, the correction (`fetch_pred` and `sample_pred`, under `uMode == 2`), so the predictor pass and the
  semi-Lagrangian step leave unit 8 as it was (seen: `advect_faces_3d.py`, `.comp`). Harmless.
- `DensityColor.mask` (hd_trio, unit 1): hd_trio builds its `BridgeInput` without a mask, so unit 1 gets texture 0
  and the shader reads it only under `has_mask` (seen: `hd_trio_render.py`, `density_color.py`, `.frag`). Harmless to
  the GL; whether hd_trio's density should be gated by a player mask is hd_trio's question, for when hd_trio's turn comes (open).

A probe that skips a sampler whose guard is off would show only real misses; a note, not a step.

The CUDA to OpenGL hand-over (`gl.Tensor`: map, copy, unmap) costs OpenGL a wait of about 1.5 ms after the copy is
done, once a frame, at the first hand-over OpenGL needs: measured in low_flow, mostly hidden in deep_flow
(deduced; low_flow -sim, 2026-12-01, adf486574: the view 1.4 ms median with the mask's hand-over, 0.023 without;
in Nsight the next GL draw 1.66 ms median after the mask's copy ends). Why OpenGL waits that long is not shown; a WDDM trace needs an
elevated shell. Untried ideas: one map and unmap for all of a frame's tensors; the hand-overs at the start of the
tick, before work that does not need them. At best about 1.2 ms of low_flow's latency, no frame rate (deduced);
parked on the user's word (2026-12-01), a note, not a step.
