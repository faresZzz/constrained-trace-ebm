# Milestone 1 journal

Frozen settings, sample sizes and dated deviations from the milestone-1
protocol (`PROTOCOLE_JALON_1_2026-11-16.md`, validated by the author on
2026-11-16). One dated entry per event; nothing is edited after the fact.

## 2026-11-16 -- step 2, judge bound

- `fsm.K_MAX` 10 -> 12: the judge accepts deadlines 11 and 12. New
  `fsm.K_MAX_V2 = 10` keeps the corpus v2 generation bound
  (`specs.RESPOND_K_MAX`, the goal cap, the manifest `k_max`) and M1's
  input k / 10 (`features.py`) where they were, so corpus v2 is unchanged.
- `tests/test_jalon1_borne.py`: 7 tests; the judge equals 1[k >= k*] on
  4 800 (walk, k) cases; four broken copies are rejected (bound left at 10,
  k* without its "+ 1", scale k / 12, generation bound 12).

## 2026-11-16 -- step 3, corpus

- Non-private labels (1.a): `generator.py`, `audit.py` and their tests are
  taken from branch `corpus-v3` (796d957). `census.py` stays at its jalon-0
  version: rule 1.d (late response) is not on this path. Generator, census
  and specs tests: 80 passed.
- Base corpus: `build.build` unchanged (root admission still asks 7 of 9
  cohorts, T3 included); its T3 pairs are not used for training: option E
  replaces them (D1). Same seed as corpus v2, 20260808.
- Option E (`option_e.py`): an exact dynamic program counts every legal walk
  with W = 1 by class (k*, from_end) and samples uniformly inside a class.
  One cell per distinct (machine, rule without its deadline). Every cell of
  a registry gives the same number of distinct traces for each (horizon,
  k*); a cell that cannot is left out of that registry and counted.
  Registries: fit (k* 5..9), and on dev and test_structural main (k* 5..9),
  extra (k* 10..12), end (k* 5..9 set by an obligation still open at the
  end). Sizes: 12 traces per (cell, horizon, k*) in fit, 4 in the others.
  Twelve in fit gives about 52 800 option-E pairs, the mass of the corpus
  v2 T3 prefixes it replaces in fit (51 328).
- Training pairs, full length: "two rules" (same trace, the largest seen
  delay below k* against the smallest from k* on) and "same delay" (one
  rule at a seen delay d, a trace with k* <= d against one of the same cell
  and horizon with k* > d). The second kind is not in the protocol: without
  it a delay-only energy wins every training pair (measured in
  `test_option_e.py`: delay-only 1.0 on two-rule pairs, 0.0 on same-delay
  pairs). Proposed to the author on 2026-11-16 with both kinds as the
  recommendation; both are built. Decided by the author on 2026-11-16 at
  20:30 UTC: both kinds, half and half (decision D5).
- T1/T2 training pairs: corpus fit prefixes minus every rule of delay 7 or
  10 (D4).
- Checkpoint selection on dev uses only rules at seen delays (dev T1/T2 and
  dev option-E pairs built like fit's): no deadline 7, 10, 11 or 12 enters
  any choice before the gate is read.

## 2026-11-16 -- step 5, M2 frozen before any dev reading

`model_v2.RecursiveEnergy`, from `cycle3-point-de-depart.md` §11.8:

- d = 128; tokens [machine ; 3 property slots ; marks ; T trace steps];
  trace token = W_e q_t + W_pre M_t + W_post M_{t+1} + W_lab (M_{t+1} labels)
  + position; property token = linear(slot vector); machine token =
  linear(flattened transitions and labels).
- Shared block: 2 x (RMS norm, 4-head attention with padding mask, RMS norm,
  SwiGLU 512). Update u <- u + 0.95 (f(u + e_x) - u) + beta eps, beta = 0.01
  in training, 0 otherwise. 4 inner iterations per outer loop; 8 outer loops
  in training, energy loss at the end of each (deep supervision, margin loss
  averaged over the loops), u detached between loops; u_0 ~ N(0, I) in
  training, 0 at evaluation; evaluation halts when |dE| < 1e-3 on two
  consecutive outer loops, or after 8.
- Head: E = sum_t sum_p gate * Bilinear(h_t, h_p).
- M2-nombre: the RespondWithin deadline is k / 10 in its slot, as in M1.
- M2-marques: that number is set to 0 in the slot and the deadline becomes k
  identical mark tokens (one learned vector plus the owner property token,
  no position), up to 12, padded beyond k. The goal's Reach deadline stays a
  number in both variants: D3-bis is about the RespondWithin deadline.
- 655 233 parameters for both variants (M1: 658 433). Float64 on CPU, like M1.
- Left out from §11.8: the noise-level embedding (jalon 2).
- `tests/test_jalon1_models.py`: the two variants share every parameter
  name; marks give exactly k live mark tokens and property tokens that do
  not move with k; a "marks but number kept" copy is rejected. Training gives
  one energy per outer loop, evaluation is deterministic; a copy that keeps
  the noise at evaluation is rejected.

## 2026-11-16 -- step 4, learned controls

M1 with part of its input hidden (`train._mask_control`): C0 hides the
whole rule (properties, transitions, labels; one constant slot left so the
energy still sums over steps); C1' hides the trace (events and state
marginal); C2 hides trigger and response in every slot and keeps the
deadline. C1 is not learned: its level is computed exactly on each registry
(`bascule.best_delay_only`).

## 2026-11-16 -- the jalon-1 corpus (night run approved by the author, 20:31 UTC)

- First build, `n_candidate_roots=600`: stopped after 5 min, registry pool
  exhausted (certified 201 of 600, C1-int eligible 27, kept 5 of 30). With
  non-private labels about 1 root in 3 is certified (corpus v2: about half).
  Rebuilt as the build itself asks, `n_candidate_roots=4000`, same seed
  20260808, no target lowered: 3 411 s. 180 roots (train 120, of which fit
  101 and dev 19; test_structural 60), registry 30 of 30, 36 608 pairs (t1
  13 648, t2 13 536, t3 9 424), RespondWithin deadlines 4..10 = 74, 68, 82,
  77, 102, 80, 57 rules.
- Provenance: the manifest names commit 5e30c66, but the build ran on the
  working tree of this lot (1.a and the K_MAX change, not yet committed).
  sha256 prefixes of the sources at build time: generator 4e6b1023e2d711d9,
  census 8ef15d30ed8b70f6, build 98811db38e01aaf4, specs ce935fbd37eabb79,
  fsm b9815b8538e1c7de, identity 8b28d0b474af5cd0, descriptors
  1e9082b32b3efe4d, intervention 42aa7e33c1f9f871, witness 3f5423a35f510814.
  The commit of this lot must carry the same files.
- Dev has 19 machines, not the 32 of corpus v2 the protocol mentions: the
  split rule (fsm_hash mod 5) is unchanged, the roots are new.
- Option E, seed 20261116, 23 s, 55 744 traces. Cells kept / left out:
  fit 269 / 30; dev main 52 / 5, extra 52 / 5, end 57 / 0; test_structural
  main 169 / 7, extra 169 / 7, end 176 / 0.
- Step 4 levels on the built registries (`results/jalon1/levels.json`; on
  test_structural only counts are read): energy by hand 1.0 on dev main,
  extra and end (threshold 0.5 chosen on fit at seen delays); rule-blind
  energy 0.0; best delay-only verdict 0.2 on main (exactly 1/5), 1/3 on extra
  (m = 3), and 0.5 on main k* 7 or 8 (computed in the tests); dev main 2 080
  traces, extra 1 248, end 2 280.
- `tests/test_build.py` failed at its reduced scale with 1.a for the same
  reason (certified 67 of 200, registry 1 of 5): 1.d was not the only cause
  of the 7 failures diagnosed on 16/11. Scale raised, targets untouched:
  `_N_CANDIDATES` 200 -> 800, the tier-floor test 60 -> 400 candidates.

## 2026-11-16/17 -- pilot (protocol step 6), and one deviation in M2

- M1 (`global`), 1 000 steps, seed 0, grid point 0 (lr 3e-4, wd 0, margin
  0.5), dev check every 250 steps on the selection slice (seen deadlines):
  0.323 s per step all included, 3.0 GB peak memory, 218 253 training
  examples, best selection accuracy 0.843 at step 750, 0 non-finite losses.
- M2-nombre as frozen on 16/11 diverged: 6.83 s per step, 9.0 GB, final
  training loss 46 107, selection accuracy 0.47-0.50. M2-marques was stopped
  by hand before its end.
- Cause, measured at initialisation on 64 fit pairs (not on dev): the
  block keeps its residual path, so f(u + e_x) ~ u + e_x and the update
  u <- u + 0.95 (f(u + e_x) - u) adds about e_x at every iteration: |u| =
  6.4, 31.8, 57.8, ... 209.0 over 32 iterations, |E| ~ 108 000. Deviation:
  an RMS norm at the output of the block (`out_norm`, 128 parameters; M2 now
  655 361 for both variants): |u| settles at 11.3 from the 5th iteration,
  |E| ~ 373 (M1 at initialisation: 206). Test `test_state_bounded`, and the
  block without the norm is rejected.
- Fit-only check, 100 steps, no dev: M1 training loss 82.7 -> 5.5; fixed
  M2-nombre 302 -> 46-76, no divergence, 6.6 s per step.
- Pilot of both M2 variants relaunched with the fix, 17/11 01:03.

## 2026-11-17 -- pilot results (1 000 steps, seed 0, grid point 0, on the Mac CPU, float64)

| model | s / step | peak memory | selection accuracy on dev (steps 250, 500, 750, 1000) |
| --- | ---: | ---: | --- |
| M1 | 0.323 | 3.0 GB | 0.756, 0.782, 0.843, 0.843 |
| M2-nombre | 6.30 | 9.5 GB | 0.784, 0.753, 0.829, 0.825 |
| M2-marques | 10.08 | 10.7 GB | 0.664, 0.723, 0.798, 0.816 |

Selection slice only (dev T1/T2 and option-E pairs at seen deadlines); no
registry and no gate measure was read. 0 non-finite losses. M2 uses about
1.6 cores; its memory rules out two M2 runs side by side on this 16 GB Mac.
