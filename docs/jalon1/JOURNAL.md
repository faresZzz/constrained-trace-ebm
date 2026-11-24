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

## 2026-11-17 -- step 7, the evaluation code (written before any full run)

- `jalon1.evaluate` (one checkpoint): threshold `bascule.threshold` on the
  whole fit registry at the seen deadlines 4, 5, 6, 8, 9 (32 280 traces x 5),
  frozen, then `bascule.report` on dev main (grid 4..9), extra (4..12) and
  end (4..9); per-trace results and energy tables saved
  (`eval_<split>_<arm>_s<seed>.json/.npz`); measure 6 = AUROC per corpus
  tier (t1, t2, t3) on the corpus pairs of the split.
- `jalon1.combine`: per arm, the 3 seeds averaged per trace
  (`bascule.seed_mean`), then machine means and the 2 000-draw machine
  bootstrap (`bascule.combined`); seeds also reported one by one. Gate
  (`bascule.gate`): lower bound > 1/5 on main and > 1/2 on main k* 7 or 8,
  strict. Paired comparisons on main by bootstrapping each machine's
  difference (same traces, same draws): every arm - C1 (C1 per trace =
  `bascule.delay_only_right`, the best shared verdict), m2_number -
  m2_marks, M1 - each M2.
- test_structural: `jalon1.read_once` writes `test_structural_read.json`;
  one arm only, each seed once; any other read is refused.
- Setting, dated here: every arm at grid point 0 (lr 3e-4, wd 0, margin 0.5),
  as in the pilot; no grid search (its cost would multiply the 33 h).
  Checkpoint kept = best selection accuracy on the dev slice (seen
  deadlines), as in `train.train_one`.
- `bascule.threshold` rewritten with sorted counts (O(n log n)); the
  quadratic search would have taken hours on 161 400 energies. Same result
  as the old code on 300 random cases with ties.
- Defect found and fixed before any result: `model_table` keyed every
  registry trace `registry:<row index>` in `FeatureCache`, which caches state
  marginals by that key alone, so dev rows reused the marginals of fit rows
  (shape error at the first run). Key now = hash of machine and events
  (`bascule.registry_key`). No earlier number used `model_table`.
- `tests/test_jalon1_eval.py`: 19 tests, each check also run on a broken
  copy (highest cut kept, energy sign flipped, "any seed right", first seed
  only, gate on the mean, gate with >=, gate without the k* 7-8 condition,
  delay-only fixed at 7, ties dropped in the AUROC, lock without seeds,
  row-index keys).
- Timing on the pilot checkpoints: M1 full dev evaluation 181 s; M2 energy
  tables 0.011 s (nombre) and 0.014 s (marques) per (trace, deadline), so
  about 40 min per M2 run (about 200 000 energies).
- Measure 5, second half ("same trace, the two rules of the machine where
  their k* differ"): not readable on the registries as built, no dev trace
  appears under two rules (0 of 2 080 main, 2 280 end, 1 248 extra). Left
  open: it needs a k* computation of each trace under the other rule of its
  machine. C2 (the first half) is measured.

## 2026-11-17 -- budget: the Mac run refused, training moves to a GPU

The author refused 33 h on the Mac (it would hold the machine) and asked first
what an ideal run needs, then which savings are acceptable, to run on Modal.

- Where a step goes, measured on the Mac (6 batches of 64 pairs, CPU):
  M1 0.47 s float64 / 0.17 s float32; M2-nombre 7.1 / 2.4 s; M2-marques
  13.2 / 4.9 s. Data stacking 0.01-0.04 s per step: a GPU is not held back by
  it. (`results/jalon1/profile_step.py`)
- Budget size: fit has 218 253 examples (t1 78 161, t2 75 532, e_rules
  32 280, e_traces 32 280), one epoch = 3 410 steps; 2 000 steps = 0.59
  epoch, and the pilot curves still rose at 1 000 steps.
- Why the project is in float64 (config.py, 13/08): reproducibility of the
  measure, not learning (float32 CPU energies moved by 5.4e-5 with the batch
  mates). Kept: training may run in float32 or bf16 autocast, evaluation reads
  the weights back in float64 on the CPU (`jalon1.evaluate`, map_location cpu).
- Code: `train_one(precision=float64|float32|bf16, device=...)`;
  `model.set_compute_dtype` sets the build dtype of both model modules and
  train_one restores float64 after a run; `train.on_device` moves (and casts)
  the stacked inputs to a GPU model; three tensors of M2 built without a
  device now follow their inputs; checkpoints record `precision` and are
  saved on the CPU. Under bf16 autocast the M2 state and the energy sum stay
  float32 by type promotion (float32 positions and gate join them): energies
  within 1.4 % of the float32 ones at initialisation.
- The float64 path is unchanged bit for bit: energies (eval and train mode)
  and gradients of M1, C2, M2-nombre and M2-marques, old code against new
  (`results/jalon1/check_float64_same.py`); a float32 run of the same check
  differs on all 12 tensors.
- `tests/test_jalon1_precision.py`: bf16 keeps a float32 energy close to the
  float32 one (pure bf16 rejected); a bf16 run records its precision, saves
  float32 weights and leaves the build dtype at float64 (a run that leaves
  float32 behind rejected); M2 on a second device (MPS here) matches the CPU
  (the old code failed: tensors built on the CPU).
- `scripts/modal_jalon1.py`: GPU measurement, one container, 3 models x
  (float32, bf16) x 200 steps, no Volume. Image built on 17/11 (dry run, no
  GPU); nothing launched without the author's go-ahead.

## 2026-11-17 -- GPU measurement on Modal (go-ahead of the author, 11:00 UTC)

`scripts/modal_jalon1.py --go`, 3 cards in parallel, 100 steps per (model,
precision), seed 0, grid point 0, one dev check at the end (included in the
time per step). Container: 4 CPU cores, 16 GiB. Prices of 17/11 ($/s): L4
0.000222, L40S 0.000542, A100-40GB 0.000583, CPU 0.0000131 per core, memory
about 0.00000222 per GiB (not read on the page, Modal's usual price).

| card | prep s | M1 f32 / bf16 s/step | M2-nombre f32 / bf16 | M2-marques f32 / bf16 | container s | cost |
| --- | ---: | --- | --- | --- | ---: | ---: |
| L4 | 136 | 0.108 / 0.067 | 0.469 / 0.498 | 0.462 / 0.503 | 350 | ~0.11 $ |
| L40S | 79 | 0.056 / 0.033 | 0.186 / 0.208 | 0.188 / 0.206 | 169 | ~0.11 $ |
| A100-40GB | 111 | 0.102 / 0.066 | 0.397 / 0.452 | 0.409 / 0.422 | 299 | ~0.20 $ |

- Peak GPU memory: M1 0.5 GB; M2-nombre 4.0 GB (bf16 2.5); M2-marques
  5.1 GB (bf16 3.2). 0 non-finite losses anywhere.
- bf16 speeds up M1 (x1.7) and slows M2 (+5 to +12 %): M2 runs 32 small
  sequential iterations, bound by kernel launches, not by arithmetic. The
  L40S is the fastest card and the cheapest per step for M2 (0.00012 $
  against 0.00015 on the L4 and 0.00027 on the A100); the A100 is twice as
  slow as the L40S here.
- Agreement: M1 at 100 steps, dev selection 0.741 float32 against 0.664 bf16
  (L40S); M2 within 0.02. 100 steps is too early to judge, but bf16 buys
  nothing on the cost that matters (M2).
- Same seed, different cards: M1 float32 final loss 2.777 (L40S) and 2.781
  (A100) against 3.259 (L4): GPU kernels are not bitwise reproducible across
  cards. Every run of the study therefore stays on one card type.
- Nothing left on Modal (`modal app list`: no running app; no Volume used).

## 2026-11-17 -- learning curve and levers (Modal L40S, go-ahead of the author)

Learning curve, float32, seed 0, grid point 0, batch 64, dev selection slice
every 500 steps, 17 000 steps (5 epochs):

| step | 1k | 3k | 5k | 7k | 9k | 10k | 11k | 12k | 14k | 17k | best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 0.849 | 0.855 | 0.883 | 0.882 | 0.893 | 0.902 | 0.894 | 0.893 | 0.898 | 0.891 | 0.906 at 15.5k |
| M2-nombre | 0.765 | 0.856 | 0.870 | 0.878 | 0.894 | 0.896 | 0.911 | 0.914 | 0.903 | 0.906 | 0.917 at 14.5k |

Both plateau from about 10 000-11 000 steps (3 epochs); the best checkpoint
is kept anyway. M1 449 s of training (0.026 s/step), M2-nombre 3 433 s
(0.20 s/step), both dev checks included. M2-nombre waited about 20 min for a
free L40S (not billed). A spike of the training loss at 4 000 steps (42.5)
did not move the dev curve.

Levers on M2-nombre, 300 steps, dev check every 100 (included):
- marginals warmed in parallel before training (`FeatureCache.warm`):
  158 036 marginals in 16 s on the Mac; tests both ways. The first-epoch
  slowdown seen in the curve log was a log-delivery artefact (lines arrived
  in bursts), not the training: the real saving is about 100 s per run.
- batch 64: 0.196 s/step; batch 256: 0.28 s/step (2.8 x the examples per
  second); batch 512: 0.47 s/step (3.3 x). Changes the optimisation (fewer
  updates per epoch): not applied, the author leans against it.
- three runs side by side on one L40S (separate processes, seeds 0-2):
  0.31-0.32 s/step each, 1.9 x the throughput of one run; no change to any
  run. A first try ran out of GPU memory: the parent kept 44 GB cached from
  the batch-512 run (`torch.cuda.empty_cache` added).
- torch.compile: dynamic shapes crashed inductor (CantSplit); with one graph
  per length, compilation had not finished 300 steps within the 10 min cap.
  Dropped (also changes the random draws inside M2).
- Modal: no app running after each run; no Volume used.

## 2026-11-17 -- before the full run: progress, guard, everything kept (asked by the author, 13:19 UTC)

- Every run writes `progress_<arm>_s<seed>.jsonl` (and stdout): every 50
  steps the mean and max loss, non-finite count, mean E_pos and E_neg, the
  share of pairs with the margin met, the gradient norm, the elapsed time;
  every dev check its selection accuracy.
- Guard (`jalon1.progress_guard`): stops the run when a loss is not finite
  or the mean loss stays above 1 000 for three windows (the diverged pilot
  reached 46 107; the healthy M2 spike of the curve was 42.5 for one step).
- Kept on the Volume and fetched before deleting it: best checkpoint, rung
  checkpoints every 3 000 steps, run report (dev curve, timing), progress
  lines, process log, per-arm manifest (git commit baked into the image,
  nvidia-smi, pip freeze, start and end), evaluation JSON and energy tables
  (.npz, fit included), evaluation errors if any. The Volume is committed
  every minute during training. A launch refuses uncommitted src/ or scripts/.
- `tests/test_jalon1_progress.py`: guard stops divergence but not spikes
  (a guard blind to the loss and one that stops on one spike rejected); a
  run reports its progress with every field (a silent run rejected).

- First smoke launch (13:36 UTC) failed at container start: the script ran
  `git` at import inside the container (no git there); stopped within a
  minute, nothing trained. `_git` now returns None there and the image env
  carries the commit.

## 2026-11-17 -- smoke test of the full chain on Modal (go-ahead 13:19 UTC)

- `--mode full --steps 300 --arms global,m2_number --seeds 0,1 --sub smoke
  --rung-every 250`, detached. Both arms trained (2 seeds side by side per
  card, 0 failed): M2 0.307 s/step, prepare 178 s per process (3 share 4
  cores). Fetched to `results/jalon1/smoke/`: 26 files (checkpoints, rungs,
  reports, progress lines, logs, manifests with commit, nvidia-smi and pip
  freeze). M1 evaluations in float64 on Modal CPU: 187 s each, 3 registries
  of 2 080 / 1 248 / 2 280 traces, AUROC per tier.
- Found: checkpoints carried git_commit = "" (no git in the container);
  `_write_checkpoint` now falls back on CTE_GIT_COMMIT (test added).
- M2-nombre evaluations in float64 on Modal CPU (8 cores): 6 096 s and
  7 215 s, not the ~40 min expected; about 1 $ each, so about 6 $ for the
  six M2 evaluations of the full run (devis now 13-14 $, not 10 $). Smoke
  scores are near 0 at 300 steps, as expected: the test checked the chain.
  Nothing failed, no error in the logs; `smoke/` deleted from the Volume.
- Budget (Captain, 17/11 17:47 UTC: 10 $ of credit left): training and
  evaluation are split. `--eval-arms` names the arms evaluated right after
  training (`global,c0,c1p,c2`, under 0.50 $); `--mode evaluate` runs the
  M2 evaluations later from the checkpoints on the Volume (or the Mac).

## 2026-11-17 -- full training launched, evaluation made portable

- Captain (18:18 UTC): train only on Modal, bring everything back to the
  Mac, leave nothing on Modal; the evaluation may run on RunPod. Launched
  18:19 UTC: `--mode full --steps 12000 --eval-arms ""` (commit 5dc671c),
  launcher kept alive under nohup + caffeinate.
- `scripts/evaluate_jalon1.py`: evaluates every best checkpoint of a folder
  (rungs left alone, done ones skipped), N side by side x T threads, one
  log each and a manifest (host, cores, threads, commit, durations).
  `scripts/pack_jalon1_eval.sh`: a tarball with the committed code, the
  corpus, BUNDLE_COMMIT and the checkpoints, for any Linux server.
  Test both ways: tests/test_jalon1_portable.py (rungs let through, done
  evaluations rerun).
- Bundle checked end to end: packed the two smoke M1 checkpoints (commit
  0e7cb7d), unpacked in a scratch folder, `uv sync --frozen`, ran the
  runner on the Mac (158 s and 189 s). Against the Modal (Linux x86)
  evaluation of the same checkpoints: same theta to 5e-15, same right rate
  on the 3 registries, same AUROC per tier, energies within 7e-14. The
  float64 measurement does not depend on the machine.
- Full training done 19:28 UTC, 18/18 runs, 0 failed, none diverged, all
  at 12 000 steps, commit 5dc671c clean. Card time: global 9 min, c0 11,
  c1p 11, c2 8, m2_number 49, m2_marks 66 (154 L40S-minutes, about 6 $
  with CPU and memory). Best dev (paired ranking, 3 seeds): global
  0.902-0.904, c2 0.902-0.915, m2_number 0.914-0.917, m2_marks
  0.909-0.914, c0 0.670-0.672, c1p 0.250 (delay-only control).
- M2 loss shows transient spikes (window mean up to 305 after step 1000,
  9-20 windows above 5 per run), each recovered within a few windows; the
  guard (1e3, 3 windows) never fired. To read at the analysis (no gradient
  clipping in the loop).
- Fetched to `results/jalon1/full/` (132 files, 224 MB: 18 best
  checkpoints, 54 rungs, 18 reports, 18 progress files, 18 logs, 6
  manifests), every checkpoint checked (float32, commit 5dc671c), then the
  `cte-train` Volume deleted; no Modal app left. Bundle for another server:
  `results/jalon1/eval_bundle.tar.gz` (all 18 checkpoints).

## 2026-11-17 -- step 7, two readings that do not wait for M2

- **C1' at 0.250 is its exact ceiling, not a fault.** The dev slice holds
  512 pairs of each tier (t1, t2, e_rules, e_traces; `jalon1.dev_slice`).
  C1' sees the rule and not the trace. In t1, t2 and e_traces both sides
  share the rule and differ only by the trace, so C1' gives them the same
  energy, and a tie is a failure (`losses.paired_ranking_accuracy`). In
  e_rules the trace is the same and only the deadline moves, which C1'
  sees. 512 / 2048 = 0.250, at every point of the three curves after step
  1500. The "about 0.5" expected earlier counted a tie as half a success.
- **M2 loss spikes.** Median gradient norm after step 1000: M2 195-275
  against 11-18 for M1 and its controls (C0 about 2). A spike window has
  one example far above the rest (`loss_max` 397-4 103 against a window
  mean of 41-305). Dev drops that follow (more than 0.03 between two
  evaluations): 1 to 4 per M2 run, the largest 0.185 (m2_marks s2, step
  6 500), each recovered; global has 0 to 1 such drop. The selected
  checkpoints are late (steps 10 250 to 12 000) and above every global
  seed, so the spikes do not touch the gate. Gradient clipping would change
  the frozen recipe: noted "to evaluate" for jalon 2, not adopted.
- **Does the loss score the switch point? Yes, and M1 still misses it.**
  (Question from the author, 18/11.) Of the 218 253 fit pairs, 32 280 are
  e_rules (same trace, deadlines k* - 1 and k*) and 32 280 are e_traces
  (same deadline d, a trace with k* = d against one with k* = d + 1): the
  switch point is trained directly, nothing has to emerge. The gate adds
  one thing the pairwise hinge does not train, a single threshold for all
  traces; the threshold-free tests of measure 4 on the main dev registry
  separate the two causes. Same trace: 1.000 for global, C2 and C1' (C1'
  does not see the trace, so this is the delay alone). Same delay, the
  test that needs the trace: global 0.549-0.562, C2 0.550-0.575, C0 (no
  rule at all) 0.573-0.581. M1 does not order "responds in d steps"
  against "in d + 1 steps" on unseen machines, without any threshold:
  the failure is not calibration. Loss changes to evaluate later (not
  adopted): pairs at more than the two neighbours of k*, a pointwise term
  that fixes the threshold.

## 2026-11-18 -- step 7, the evaluation on every core

- One evaluation cut into parts (`jalon1 evaluate-part`, `jalon1 merge`,
  `scripts/evaluate_jalon1.py --parts auto`): part i computes the batches
  whose number is i modulo the count, for the four tables and the
  detection pairs; the batches are cut exactly as in one piece, so the
  energies are the same. `bascule.merge_parts` refuses a cell missing or
  filled twice. The runner reads the cores and memory the container
  really gives (CPU affinity, cgroup), runs one single-thread process per
  core within 1.5 GB each, and three parts per process.
- Checked on the Mac: C2 seed 0 in 4 parts against its one-piece
  evaluation of 17/11: every table identical to the bit (largest
  difference 0.0), same theta, same right per trace on the three
  registries, same AUROC. Wall time 146 s on 4 single-thread processes
  against 436 s for one piece on 4 threads.
- Measured on one Mac core: 1/32 of M2-nombre 138 s, 1/32 of M2-marques
  220 s; the six M2 evaluations are about 9.6 core-hours.
- `tests/test_jalon1_parts.py`: merge and plan, each check also rejected
  on broken copies (merge without coverage check, duplicates accepted;
  plan blind to memory, one part per evaluation).
- To evaluate (author, 18/11 09:09 UTC): on Vast (Ryzen 9 5900XT, 16
  cores / 32 threads) `--parts auto` started 30 single-thread processes
  and no part was done after 35 min, slower than the 30-45 min estimated
  for the whole. The processes do not communicate; the estimate counted
  32 threads as 32 cores. After the run: compare the part durations of
  the manifest with the Mac single-core measure, then default
  `usable_cores` to physical cores (threads as an option if the measure
  says they pay) and read the cgroup v1 CPU quota too. Not changed during
  the run.
  Machine readings at 40 min (09:11 UTC): 30 processes at 99.9 % of a
  logical CPU, 1 thread each, 0.94 GB each, 38 GB free, no swap, cgroup v2
  quota 30.7 CPU read correctly; top 72.7 % user, 21.6 % system. Likely
  cause of the system time: glibc returns large float64 buffers to the
  kernel on every free (mmap threshold), so pages are faulted and zeroed
  again; to test with MALLOC_MMAP_THRESHOLD_ or jemalloc, with physical
  cores only.
  Confirmed (09:12 UTC): 23 270 to 24 000 minor page faults per second
  per process over 10 s. Watcher cap 6 h (15:10 UTC), fetch then destroy.

## 2026-11-18 -- step 7, the gate on dev: no model passes

- M2 evaluations on Vast (Ryzen 9 5900XT, 16 cores / 32 threads, 30
  single-thread processes, 15 parts per evaluation), 2 h 47 wall, 0.69 $,
  6/6 merged, returncode 0. Unpacked into `results/jalon1/full/`
  (Vast logs in `results/jalon1/vast_m2/`). `combine` ->
  `results/jalon1/combined_dev.json`.
- Main registry of dev, right switch (mean of 3 seeds per trace, machine
  bootstrap, 19 machines), mean [low, high], then k* 7-8 low:
  m2_number 0.200 [0.182, 0.218], 0.228; c2 0.188 [0.168, 0.207], 0.214;
  m2_marks 0.187 [0.165, 0.207], 0.177; global 0.146 [0.129, 0.162],
  0.144; c1p 0.050 [0.038, 0.064], 0.032; c0 0 [0, 0], 0.
  Gate (low > 0.2 and k* 7-8 low > 0.5): **no arm passes**. Paired
  differences: m2_number - C1 0.000 [-0.018, 0.018], m2_marks - C1
  -0.013 [-0.035, 0.007]; m2_number - m2_marks 0.014 [-0.006, 0.035];
  M2 above M1 (global - m2_number -0.055 [-0.081, -0.033]).
  Extrapolation registry (k* 10-12, not required): every arm 0.02-0.06.
- Every learned arm sits on the delay-only level (0.2). C2, which hides
  trigger and response and keeps only the deadline, is level with M2.
- **The same-delay pairs are not fitted, even on the training machines.**
  Threshold-free same-delay test (measure 4) on the fit registry, whose
  pairs are the ones trained as e_traces: global 0.607-0.639, c2
  0.617-0.628, m2_number 0.572-0.583, m2_marks 0.574-0.588, and c0 (no
  rule) 0.591-0.606; on dev main 0.55-0.58 for all. The failure is not
  generalisation to new machines: the models do not learn to order "responds
  in d steps" against "in d + 1 steps" at all; their 0.6 comes from trace
  features that do not depend on the rule (c0 has it too).
- Detection AUROC is fine (t1 0.83-0.95, t2 0.81-0.89; M2 best), as is
  the same-trace test (1.0): the models learn "a larger deadline is more
  permissive" and fault detection, not the timing.
- No model chosen, so `test_structural` is not read and stays sealed for
  a later model. H3 on this setup: B (a delay-only shortcut).
- Next step proposed to the author (not done): a fit test on a few
  machines with same-delay pairs only (can M1 / M2 even fit them?), on
  the Mac, before any change of loss, data or model (which would need a
  dated protocol revision, R1).
- Speed reading for later: process time per evaluation on Vast, M2-nombre
  31.1 h / 3, M2-marques 47.9 h / 3, against 3.7 h and 5.9 h on one Mac
  core: 8.2x per process, 2x from two processes per core, the rest from
  the system time (page faults) and x86 float64 against Apple's matrix
  units. The whole job was worth about 3.4 Mac cores: the Mac (4 + 4
  cores) would likely have been as fast, for free (estimate, not run).
- Vast closing note (18/11): bill 0.683 $ (+0.006 $ for an instance that
  never started); 2 of 12 instances stopped before boot (the launcher gives
  up after 3 min). Launcher `least-action-wm` commit 8c04ac8,
  `scripts/vast_run.py offers|plan|go --cpu-only`, `check` lists what is
  left. Allocator settings to test with the process count:
  MALLOC_ARENA_MAX, MALLOC_TRIM_THRESHOLD_, MALLOC_MMAP_THRESHOLD_, or
  jemalloc.
  For the next CTE computations, the full Vast / RunPod comparison and the
  launcher's how-to live in `least-action-wm/.agents/notes/outils/
  vast-vs-runpod.md`: Vast boots in about 1-5 min (RunPod install 10-46
  min); pure CPU about 0.003 $ per vCPU-hour on Vast against 0.04 $ on
  RunPod; launcher filters reliability >= 99 %, CPU >= 4 GHz, network
  >= 500/200 Mb/s; fast per-core CPU matters more than the card.
  Summary page: `least-action-wm/.agents/notes/passation/vast.md`
  (billing: GPU only while running, disk for the whole life of the
  instance, so always destroy it; network about 0.01-0.02 $).

## 2026-11-18 -- diagnosis: the fit test (exploratory, outside the protocol)

`scripts/fit_test_jalon1.py <arm> <steps> <machines>`: train on nothing but
same-delay pairs (e_traces) of the first n fit machines (sorted hash),
80 % of the pairs for training and selection, 20 % held out on the same
machines, and the pairs of the next n machines; float32, CPU, grid point
0, seed 0. Results in `results/jalon1/fit_test/`. The Mac was shared with
another project's test suite (times not comparable).

| arm | machines | steps | train | held-out, same machines | other machines |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 | 2 | 250 | 0.925 | 0.908 | 0.394 |
| C0 | 2 | 250 | 0.952 | 0.917 | 0.419 |
| M1 | 8 | 1000 | 0.912 | 0.843 | 0.512 |
| C0 | 8 | 1000 | 0.957 | 0.829 | 0.528 |
| M1 | 32 | 1000 | 0.811 | 0.784 | 0.569 |
| C0 | 32 | 1000 | 0.771 | 0.749 | 0.611 |
| M1 | 101 (all fit) | 1000 | 0.721 | 0.688 | -- |

- M1 is level with C0, which sees no rule at all, at every size: what M1
  fits is trace features of each machine, learnt by heart, and the fit
  falls as machines are added; on other machines both stay near 0.5-0.6.
- Why, from the code (`model.EnergyModel.forward`): the rule's properties
  (trigger one-hot, response one-hot, k / 10) never enter the encoder;
  they reach the energy only through `slot_embed` (linear) in the
  bilinear head, e_{t,p} = h_t^T W (A props_p + b), which is affine in
  the property vector. "Steps between this trigger and this response,
  against k" needs a product of trigger, response and k; an energy affine
  in each of them cannot form it. Within one machine the rule is fixed,
  so a per-machine fit needs no reading. A limit of construction: more
  steps or data will not lift it.
- M2 does not have this limit (property tokens and arrival labels inside
  the attention); on the shared Mac it takes more than 1 h for 250 steps.
  The same test at 32 machines for M2-nombre, M2-marques and C0 proposed
  on a rented card (under 1 $), waiting for the author's go.
- Same test on a rented RTX 5070 Ti (Vast, 2 000 steps, 32 machines, 4
  arms side by side; a first try failed in 6 min on torch's file-descriptor
  tensor sharing, fixed with the file_system strategy): train / held-out
  same machines / other machines: C0 0.842 / 0.786 / 0.616; M1 0.855 /
  0.802 / 0.553; M2-nombre 0.728 / 0.713 / 0.571; M2-marques 0.716 /
  0.713 / 0.580. On the Mac at 2 machines, 250 steps: M2-nombre 0.846 /
  0.750 / 0.333, M2-marques 0.848 / 0.775 / 0.346. M2 learns more slowly
  and no arm beats the rule-blind C0 on other machines.
- Hypothesis: the block is linking the rule's symbols (trigger event,
  response proposition) to the same symbols in the trace and the machine.
  Test: `FIT_CANON=1` renames every example so that its trigger is event
  0 and its response proposition 0 (the same swap on trace, transitions,
  labels and every property slot: a renaming, same automaton, same
  verdict). `scripts/check_fit_canon.py` checks it both ways (trigger and
  response at index 0, trigger count in the trace preserved; a renaming
  that forgets the trace is caught).
- Canonical names on the card (same 4 arms, 32 machines, 2 000 steps),
  train / held-out / other machines: C0 0.858 / 0.805 / 0.665; M1 0.844 /
  0.796 / 0.588; M2-nombre 0.776 / 0.757 / 0.660; M2-marques 0.777 /
  0.769 / 0.668. A small gain for every arm, C0 included (the renaming
  tells the trace which event is the trigger), and still no arm above C0.
- `scripts/fit_test_gru.py`: small models on the same pairs, split and
  loss, 32 machines, 2 000 steps, CPU (seconds to minutes). "bits" = two
  bits per step written relative to the rule (the rule's trigger just
  happened; the state reached carries the rule's response) and k / 10;
  "raw" = event one-hot, labels of the state reached, the rule's trigger
  and response one-hots and k (the link is left to learn); "canon" = raw
  with canonical names. Other machines:

| model | bits | raw, canonical names | raw |
| --- | ---: | ---: | ---: |
| GRU (hidden 32) | 0.999 (0.998 without k) | 0.997 | 0.657 |
| transformer (d 64, 2 layers, learned positions, energy summed) | 0.936 | 0.816 | 0.634 |

- Reading. (1) The signal is in the data: a 32-unit GRU learns the
  ranking on unseen machines in 24 s. (2) What blocks is linking the
  rule's symbols to the trace's: the same GRU on raw inputs falls from
  0.997 to 0.657 when the names differ from machine to machine. (3) The
  way of computing matters second: attention with learned positions
  counts elapsed steps less well than a recurrence (0.936 against 0.999
  on bits). (4) M1 and M2 do not even profit from canonical names: their
  rich input (machine, marginals, other properties) offers per-machine
  shortcuts, which C0 shows are worth 0.6-0.67, and they take those
  (M2 is also still underfitted at 2 000 steps: train 0.78).
- Caveat: same-delay pairs only need k*(tau), not k (the GRU without k
  gets 0.998); the gate needs k. Not yet measured on the gate.
- Cost of the three card runs: about 0.25 $ (estimate; bill to read).

## 2026-11-18 -- diagnosis: the small recurrent network on the real gate (exploratory, outside the protocol)

- Go-ahead of the author (15:56 UTC, "oui verifie sur le mac"). `scripts/gate_test_gru.py`, Mac CPU, free.
  Training: the option-E pairs of the fit registry only (two rules on one trace, and same delay; seen
  deadlines 4, 5, 6, 8, 9: no rule of delay 7 or 10 and more), 64 560 pairs, 4 000 steps, margin loss as in
  the fit test. The corpus t1/t2 pairs are left out (their faults may come from the rule's other properties,
  which the two bits do not see). Measured exactly as the arms: threshold on the fit registry at the seen
  deadlines, frozen; dev main / extra / end; 3 seeds averaged per trace; machine bootstrap; `bascule.gate`.
- **The link between rule and trace is given by hand** in "bits" (the trigger and response bits are computed
  from the rule's own symbols) and in "raw, canonical names" (the renaming puts the rule's trigger and response
  on index 0). Only "raw" and "match" leave it to learn.
- Check in both directions before training (rule 31): k* recomputed from the bits alone equals the registry's
  k* on 32 280 / 32 280 fit traces; the same bits read one step late (the state before the event) give the
  right k* on 1.4 % only.
- Gate on dev main (lower bounds, 3 seeds; gate: > 0.2 on every trace, > 0.5 on k* 7-8):

| model, inputs | all traces | k* 7-8 | passes | extra (k* 10-12) | end |
| --- | ---: | ---: | :---: | ---: | ---: |
| GRU, bits + k | 0.898 | 0.932 | yes | 0.429 | 0.330 |
| GRU, raw, canonical names + k | 0.889 | 0.888 | yes | 0.397 | 0.248 |
| GRU, raw + k | 0.178 | 0.224 | no | 0.004 | 0.165 |
| raw bound to the rule by a learned product, then GRU ("match") | 0.254 | 0.342 | no | 0.012 | 0.191 |
| transformer (as in the fit test), bits + k | 0.386 | 0.419 | no | 0.107 | 0.169 |
| control: GRU, bits, k hidden | 0 | 0 | no | 0 | 0 |
| control: GRU, bits, k shuffled between examples at training | 0.004 | 0 | no | 0 | 0.002 |

- Main registry, GRU on bits, by k* (seeds 0/1/2): k* 5: 0.90/0.92/1.00, 6: 0.99/1.00/0.98, 7: 0.99/0.99/0.94,
  8: 0.97/0.96/0.86, 9: 0.81/0.70/0.73. The held-out delay 7 is placed as well as its neighbours: k read as
  a number (k / 10) interpolates. One switch on 99-100 % of traces; misses are one step off (gap -1 or +1).
- Reading. (1) With the link given, a 32-unit recurrent network passes the gate far above both bars, in
  40 s per seed, and the two controls fall to 0, the level of a k-blind energy (Statement 3): the gate
  measures the reading of k. (2) Without the link, the same network lands at 0.178 / 0.224, the level of the
  learned arms of the full run (M2-nombre 0.182 / 0.228): the full run's failure is reproduced by the link
  alone. (3) A generic product layer (query-key style, learned projections of the step and of the rule) does
  not learn the link from these data (0.254 / 0.342). (4) The way of computing matters too: the transformer
  on the same bits fails (0.386 / 0.419).
- What does not work yet, reported (not required by the gate): extra (k* 10-12, deadlines never trained)
  0.40-0.43, against a delay-only level of 1/3: the switch comes 1-2 steps early. End (k* set by an
  obligation still open at the end of the trace) 0.25-0.33, and 0.04-0.08 on k* 7-8: the switch comes one
  step early. The fit registry has no trace of this kind (`REGISTRIES["fit"]`: from_end False), so the
  "+1 for the final state" of the open obligation is never taught.
- Not a result of the protocol: the frozen arms are M1 and M2. A model of this kind (M3) enters only through
  a dated revision (R1); the link must then be learned, not given (next entry).

## 2026-11-18 -- decisions for the next training (the author, 16:12 UTC, through the project chat)

- During training, follow the score of each kind of pair apart (t1, t2, e_rules, e_traces), not only the
  mixed accuracy: a mixed score hid that the same-delay pairs stayed at C0's level.
- Later, not now: a learned link by renaming at random (one permutation of event and proposition names per
  example, the same for the rule, the trace and the machine), with invariance tests, a mismatched-rule
  control, and the single reading of test_structural.

## 2026-11-19 -- independent review of the diagnosis (exploratory, outside the protocol)

- Asked by the author: an independent reading of the jalon-1 failure and of the proposed corrections. Report:
  https://claude.ai/artifact/Aim8TMT3gUF3NG5aPN9iR8. Script `scripts/gate_test_review.py`, results
  `results/jalon1/gate_test_review/` (one JSON per configuration, `screen1.log`, `confirm3.log`). Mac CPU, free.
  Same option-E pairs of fit, margin loss, frozen threshold, registries, bootstrap and gate as `gate_test_gru.py`;
  only the network changes. All networks read the raw step (event, labels reached, the rule's trigger and
  response one-hots, k / 10).
- Two facts the 18/11 reading had not weighed. (1) The corpus has 6 events and 6 propositions: 36 (trigger,
  response) couples, all 36 in fit (269 rules), the 22 of dev main too: there is no unseen name. (2) The raw GRU
  of 18/11 does not fit its own training pairs: two-rule pairs 1.0, same-delay pairs 0.74 (mixed 0.87) after 4
  epochs. Its failure on the gate says nothing on what can be learned.
- The chain reproduces the 18/11 numbers to the digit: raw GRU seed 0 main right 0.20745614; imposed equality
  (the two bits recomputed from the raw inputs by a dot product) + GRU 0.898 / 0.932, extra 0.429, end 0.330.
- Gate on dev main, lower bounds (all traces > 0.2, k* 7-8 > 0.5), 3 seeds unless said:

| network (raw inputs) | link given | names shuffled | all | k* 7-8 | passes | same-delay pairs fitted (train) |
| --- | --- | --- | ---: | ---: | :---: | ---: |
| GRU 32, one layer (the 18/11 network) | no | no | 0.178 | 0.224 | no | 0.74 |
| GRU 32, one layer (1 seed) | no | yes | 0.210 | 0.374 | no | 0.71 |
| per-step MLP (64 -> 8), then GRU 32 | no | no | 0.402 | 0.417 | no | 0.96-0.98 |
| per-step MLP (64 -> 8), then GRU 32 (6 345 parameters) | no | yes | 0.741 | 0.746 | yes | 0.995 |
| control: the same, k hidden | no | yes | 0 | 0 | no | 0.99 |
| shared learned code (M3 piece 1), then GRU 32 | wiring | no | 0.860 | 0.847 | yes | 0.999 |
| imposed equality (two bits), GRU 32 | yes | no | 0.898 | 0.932 | yes | 0.999 |
| imposed equality (two bits), LSTM 32 | yes | no | 0.893 | 0.903 | yes | 0.999 |

- Swapped rule (protocol measure 5, made readable): on dev main the rule's trigger is replaced by another event,
  the trace untouched; kept, the 2 257 swaps whose new k* is in 5..9, reached by an observed response, and differs
  from the old one. Generic network with shuffled names: switch at the new k* 0.79-0.81, at the old one 0.05-0.06.
- Checks in both directions: a renaming keeps the two bits on 100 % of the checked examples, a renaming of the
  trace that forgets the rule on 2.7 %; k* recomputed from the raw bits equals the registry on 2 080 / 2 080 dev
  main traces, the same bits read one step late on 2.6 %.
- Reading. (1) The link between rule and trace is learnable from these data by a generic network a hundred times
  smaller than M2: "the link must be given" (18/11) is withdrawn. (2) Shuffling names helps the network that has a
  per-step layer (0.40 -> 0.74) and not the one-layer GRU (0.18 -> 0.21); these networks do not see the machine,
  so the effect is not the removal of per-machine shortcuts. (3) Giving the link is not a leak of the label (k
  hidden gives 0) but an imposed structure: it follows from the renaming symmetry of the verdict, and it removes
  "linking" from what the gate certifies. (4) A hypothesis that lost: an LSTM (additive cell) does not place the
  deadlines 10-12 better than the GRU (extra 0.331 against 0.429).
- Limits: dev read 8 more times; only the deadline rule on W = 1 traces (no transition or never fault); the cause
  of M2's failure is inferred from small networks, not isolated on M2; test_structural not read.

## 2026-11-23 -- decisions of the author (16:11 UTC) and protocol revision R1

- The author kept the four recommendations of the review ("ok vas y applique les changements recommendes"):
  D6 official model M3 = a generic stateful network trained with shuffled names, the imposed-equality model as a
  ceiling; D7 the single gate becomes three measures (link, count, compare); D8 M1 and M2 are stopped and stay in
  the report as a negative result; D9 the deadlines 10-12 are a declared limit (reported, never required, nothing
  tuned for them).
- Revision written: `docs/jalon1/PROTOCOLE_JALON_1_R1_2026-11-23.md` (statements 5 and 6, M3 and its three learned
  controls, the end-of-trace stratum added to fit, the three clauses of the gate with the level of each cheater,
  seeded controls of the new measures, two rules of method, order of work). Three precisions wait for the author
  (the bars of "link" and "count", the share of the end-of-trace stratum, M3 not seeing state identities); the
  defaults written in R1 apply meanwhile.
- R1 must be committed before any dev reading of M3 (its commit is its timestamp). Steps 1-4 of R1 do not read dev.

## 2026-11-23 -- R1 steps 1-4: code, seeded checks, and the fit test (no dev reading)

- Code (written by Codex gpt-6.1-sol from a brief, `results/jalon1/r1_impl/consigne.md`; the whole diff read and
  the tests rerun by the reviewing thread): `model_v3.py` (M3 `StatefulEnergy`, sizes S and L, and the
  imposed-equality ceiling), `jalon1_r1.py` (shuffled names, the `fit_end` stratum, the "link" and "count"
  measures, `gate_r1`, a FIT-only training loop that keeps the last step: no dev selection), 8 arms in `train.py`
  (`m3s`, `m3l`, each with `_blind`, `_khid`, `_eq`), `scripts/fit_ladder_m3.py`, `tests/test_jalon1_r1.py`.
  Parameters: M3-S 10 377 (per-step input 85 numbers), M3-L 22 929, the ceiling at size S 6 729.
- Data: `python -m constrained_trace_ebm.jalon1 build-e-r1 data/corpus_j1 data/corpus_j1/option_e.json
  data/corpus_j1/option_e_r1.json` (24 s). The 55 744 rows of `option_e.json` come out identical; 11 960 `fit_end`
  rows added (299 cells, none left out, 4 per cell, horizon and k*).
- Checks in both directions: 14 new tests, with the 45 of test_bascule / test_option_e / test_jalon1_eval /
  test_jalon1_models: 59 passed. Three wrong versions written on purpose are each caught: the rule's trigger
  renamed with the propositions' permutation (3 tests fail), J computed with "or" instead of "and" (2 fail), M3
  reading one state identity (1 fails).
- One hole found in R1's table by the implementer: "compare and link pass, count fails" had no sentence. Added to
  R1 and to `gate_r1`.
- Fit test (R1 step 4), FIT machines only, seed 0, ranking accuracy per kind of pair (t1, t2, two delays, same
  delay, end of trace), `results/jalon1/r1_fit_ladder/`:

| run | steps | pairs | t1 | t2 | two delays | same delay | end of trace |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| M3-S, 2 machines | 2 000 | training | 1.000 | 0.998 | 1.000 | 0.772 | 0.769 |
| M3-S, 2 machines | 8 000 | training | 1.000 | 1.000 | 1.000 | 0.962 | 0.894 |
| M3-S, 2 machines | 8 000 | held out, same machines | 1.000 | 1.000 | 1.000 | 0.943 | 0.797 |
| M3-S, 32 machines | 6 000 | training | 0.999 | 0.994 | 1.000 | 0.795 | 0.883 |
| M3-S, 32 machines | 20 000 | training | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| M3-S, 32 machines | 20 000 | held out, same machines | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| M3-S, 32 machines | 20 000 | the next 32 FIT machines | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| M3-S, 32 machines, kinds drawn equally | 6 000 | training | 0.999 | 0.997 | 1.000 | 0.959 | 0.989 |

- Reading. Size S fits every kind of pair, and the fit carries to FIT machines it never trained on. The same-delay
  pairs are 13 % of the pairs and are learnt last (the curve on the fixed slice reaches 1.0 at step 14 000 on 32
  machines): at 6 000 steps they were still at 0.80, the dilution already seen with M2. Followed apart, it shows.
- Frozen before any dev reading: **20 000 steps**, plain sampling as in the protocol, last-step checkpoint.
  Drawing the kinds of pair equally (`balanced=True`) learns about three times faster; it is built and left off
  (not in R1).
- Left for the next step (R1 steps 5-6): the script that assembles, for three seeds, the main tables, the swapped
  tables and the blind control into `gate_r1` (the measure functions exist and are seeded; only their assembly on
  trained checkpoints is missing). Nothing has been evaluated on dev or test_structural.
- Go-ahead of the author to commit (23/11, 17:07 UTC, "ok pour commiter"). R1, the code of steps 1-4, the fit test
  and the 19/11 review files are committed together, locally; this commit is R1's timestamp. No M3 energy has been
  computed on dev or test_structural before it.

## 2026-11-23 (evening) -- R1 steps 5 and 6: trainings on the Mac, the three clauses read on dev

- Assembly written before any dev reading (`jalon1_r1.evaluate_links`, `combine_r1`; CLI `evaluate-links`,
  `combine-r1`). Its test feeds hand-written energies on FIT rows posing as dev: the exact judge passes the three
  clauses, a model that ignores the swapped rule fails "link" (J = 0), a blind control equal to the model fails
  "count", the smaller passing size is kept. Four wrong versions of the assembly are each caught: swapped table
  replaced by the original one, the model paired with itself instead of its blind control, the larger size kept,
  seeds holding other swaps accepted. `tests/test_jalon1_r1.py`: 15 passed.
- Trainings (R1-5): 8 arms x 3 seeds, 20 000 steps, FIT only, float64 on the Mac's CPU, one thread per run, 7 runs at
  once, 18:14 to 19:32, all 24 exit 0. Final point of the fixed FIT slice: M3-S, M3-L and both ceilings at 1.000 on
  every kind of pair; rule-blind 0 on "two delays", 0.61 to 0.69 on "same delay"; k hidden 0 on "two delays",
  0.97 to 1.00 on "same delay".
- Dev (R1-6), main registry, 2 080 traces on 19 machines, 3 seeds averaged per trace, lower bound of the machine
  bootstrap in brackets (`results/jalon1/r1_train/eval_dev/`):

| arm | compare: right switch | k* 7-8 | link J trigger | link J response | same-delay score | count: minus blind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3-S | 0.983 [0.973] | 0.985 [0.974] | 0.970 [0.955] | 0.982 [0.971] | 1.000 | +0.453 [0.440] |
| M3-L | 1.000 [1.000] | 1.000 [1.000] | 0.999 [0.998] | 0.999 [0.997] | 1.000 | +0.445 [0.433] |
| ceiling S (equality) | 0.998 [0.997] | 0.999 [0.997] | 0.995 [0.989] | 0.998 [0.995] | 1.000 | +0.453 [0.439] |
| ceiling L (equality) | 1.000 [1.000] | 1.000 [1.000] | 1.000 [1.000] | 1.000 [1.000] | 1.000 | +0.445 [0.433] |
| rule-blind S / L | 0 / 0 | 0 / 0 | -- | -- | 0.55 / 0.56 | -- |
| k hidden S / L | 0 / 0 | 0 / 0 | -- | -- | 0.88 / 0.87 | -- |

- Swaps kept: 2 257 trigger swaps, 1 121 response swaps. Right switch under the swapped rule: M3-S 0.983 [0.974]
  and 0.992 [0.985], against a delay-only level of 0.218 and 0.227.
- Gate: M3-S passes the three clauses, so does M3-L; **smallest passing size: M3-S**. Licensed sentence, on dev:
  "the model reads the rule: it links, counts and compares" (H3: A). The two blind controls sit exactly at their
  demonstrated level (0).
- Breakdowns of M3-S: right switch by k* 5 to 9: 0.970, 0.985, 0.985, 0.982, 0.986; by horizon 22 / 30: 0.988 /
  0.974; by seed: 0.999, 0.991, 0.954 (seed 2 is the weaker one, also on J: 0.916 and 0.933).
- Reported, not gated. Extrapolation (k* 10-12, limit D9): M3-S 0.443, M3-L 0.553, ceilings 0.641 / 0.640. End of
  trace on dev: M3-S 0.971, M3-L 0.991. Detection AUROC (t1, t2, t3): M3-S 1.000, 1.000, 0.993. Verdicts with the
  names shuffled at evaluation (one fixed permutation per trace): agreement M3-S 0.999, 0.998, 0.989, M3-L 1.000,
  1.000, 1.000 (`report_r1_dev.json`).
- Reading. On dev the learned link costs little next to the ceiling (S: 0.983 against 0.998). The count clause is
  passed by a wide margin, but the k-hidden control already reaches 0.87 on the same-delay pairs: knowing who
  triggers and who responds is most of that test; the protocol compares to the rule-blind control, as written.
  This dev score is optimistic (the M3 family was chosen after reading dev, R1 « Ce que cette révision
  reconnaît »). The step from the 19/11 exploratory 0.74 to 0.98 is not isolated (more steps, the end-of-trace
  stratum, transition and "never" faults in training, a different size); it is not claimed as an effect.
- Next: R1-7, test_structural read once for M3-S, with the author's go-ahead only.

## 2026-11-23 (night) -- R1-7 prepared: what is read on test_structural, written before the read

- Go-ahead of the author (23/11, 19:12 UTC, "ok vas y fait le"): local commit of R1 steps 5-6, then test_structural
  read once for M3-S.
- A gap in R1, settled by the protocol's own clauses and written here before the read: the « compter » clause is a
  paired difference to the rule-blind control, and the citation rule puts the measure beside the equality ceiling.
  Both need their test_structural tables. Read, once per seed: M3-S (seeds 0, 1, 2), then its rule-blind control
  and its ceiling, same size, same seeds. Nothing is chosen from the controls (M3-S was chosen on dev); M3-L and the
  k-hidden control are not read.
- `jalon1.read_once` now admits the controls of the chosen M3 size only, each seed once, only after the model's
  own seed, and never as a first read; `evaluate_links` accepts test_structural only for a seed already read under
  that lock, once. Both ways: the new lock test passes on the real code and fails on a loose lock (any control
  suffix) and on the real lock without the seed-order check.

## 2026-11-23 (night) -- R1-7: test_structural read once for M3-S

- Run by the author on the Mac (`results/jalon1/r1_train/test_r1.sh`, 20:46 to 21:02 local time), after commit
  fd7d324. Lock: `{"arm": "m3s", "seeds": [0, 1, 2], "controls": {"m3s_blind": [0, 1, 2], "m3s_eq": [0, 1, 2]}}`.
- Main registry of test_structural, 6 760 traces on 60 machines never trained on, 3 seeds averaged per trace, lower
  bound of the machine bootstrap in brackets (`results/jalon1/r1_train/eval_test/`):

| arm | compare: right switch | k* 7-8 | link J trigger | link J response | same-delay score | count: minus blind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3-S | 0.986 [0.981] | 0.989 [0.982] | 0.975 [0.966] | 0.974 [0.967] | 1.000 | +0.456 [0.444] |
| ceiling S (equality) | 0.999 [0.998] | 0.999 [0.998] | 0.995 [0.994] | 0.996 [0.994] | 1.000 | +0.456 [0.444] |
| rule-blind S | 0 | 0 | -- | -- | 0.54 | -- |

- Swaps kept: 8 588 trigger, 3 659 response; right switch under the swapped rule 0.986 [0.980] and 0.986 [0.982]
  against delay-only levels 0.221 and 0.231.
- **Gate: M3-S passes the three clauses on test_structural.** Licensed sentence: "the model reads the rule: it
  links, counts and compares" (H3: A), with the measures above, beside the ceiling.
- Breakdowns of M3-S: by k* 5 to 9: 0.978, 0.984, 0.987, 0.989, 0.987; by horizon 22 / 30: 0.990 / 0.980; by seed
  0.993, 0.997, 0.965 (seed 2 again the weaker one; J 0.946 and 0.927).
- Reported, not gated: extrapolation (k* 10-12, limit D9) 0.443 [0.435], ceiling 0.641; end of trace 0.960;
  detection AUROC t1, t2, t3: 1.000, 0.999, 0.998.
- What this does not say. The bench has 6 event names and 6 propositions, all 36 pairs seen in fit: it does not
  separate "learned equality" from "a 36-cell table" (gap already on the register). The count clause is passed
  against the rule-blind control as written; the k-hidden control already reaches 0.87 on dev on the same test.
  Long deadlines are not solved (0.44).

## 2026-11-24 -- option A, held-out couples: plan written before any training or dev reading

- Decision of the author (24/11, "ok oui", read as option A and confirmed in one line in the thread before this
  entry). Reported, not a gate: it answers a gap of the register ("the bench does not separate learned equality
  from a 36-cell table"), it decides nothing about jalon 1, whose gate was read on test_structural (R1-7).
  test_structural is never read again; everything below is on FIT and dev.
- The question. The 36 (trigger, response) couples are all in FIT. Does M3-S read the rule by linking the trigger
  and the response each on its own, or does it rely on having seen each couple?
- Training (`jalon1_holdout.run`, `jalon1_r1.fit_model(..., held=HELD)`): M3-S exactly as R1 (FIT only, 20 000
  steps, Adam 1e-3, batch 64, margin 0.5, float64 CPU, final checkpoint, names shuffled), seeds 0, 1, 2, except that
  six couples are never visible to the network: a training permutation that would show one, on either side of a
  pair, is drawn again. HELD = {(event i, proposition i+1 mod 6), i = 0..5} in the network's column order: one
  couple per trigger and one per response, so each trigger and each response is still seen with five partners.
  With `held=None` the training is unchanged (same weights after 20 steps as the committed code, checked).
- Evaluation (`jalon1_holdout.evaluate`), dev main registry (2 080 traces, 19 machines). A renaming of the names is a
  symmetry of the judge (R1, statement 5), so each trace is read twice under a fixed-seed permutation: "held" (its
  couple becomes a held couple) and "seen" (a seen couple). Threshold of each seed frozen on FIT at the seen
  delays, under seen names only. Measures, three seeds averaged per trace, machine bootstrap (2 000 draws):
  (1) compare: right switch under held names, under seen names, and held minus seen paired on the same traces;
  (2) link: J (right under the original and the swapped rule) for trigger and response swaps (R1 swaps), "held" =
  the swapped rule's couple is held and the original's is seen, "seen" = both seen; held minus seen paired.
  Reference arm, read the same way: the committed M3-S of R1 (seeds 0-2, every couple seen in training), which
  should show no gap; it tells what renaming alone costs.
- Reading written now. Learned linking: held close to seen (the paired difference's interval near 0). A couple
  table: held far below seen. Anything between is reported as it is, with the reference beside it. No threshold
  turns this into a pass or fail, and nothing is tuned after reading.
- Seeded both ways (`tests/test_jalon1_holdout.py`, 8 passed, with the 15 R1 tests): the inverse used to locate a
  renamed couple matches `rename` (forward reading caught); training never shows a held couple, plain training
  does; `avoiding` and `targeted` give the asked couples on 100 % of FIT examples, and fail with the forward
  reading; a table without renaming shows the corpus couples; the measure gives held minus seen = 0 for the exact
  judge and -1 for a "couple table" (shifted judge on held couples), for compare and for J.
- Cost: the Mac, free; about 20 min of training (3 runs at once, one thread each) and about 12 min of evaluation,
  launched detached (nohup caffeinate), output in `results/jalon1/holdout/`.

## 2026-11-24 -- option A, held-out couples: result (reported, not a gate)

- Run as planned (commit c51e8ba before the run): three M3-S trainings with the six HELD couples never visible,
  13:26 to 13:54 local time, all exit 0; final FIT slice 1.000 on every kind of pair (seed 1: 0.984 on e_traces).
  Evaluation 13:54 to 14:00 (`results/jalon1/holdout/holdout_dev_held.json`, `holdout_dev_reference.json`).
- Dev main registry, 2 080 traces on 19 machines, 3 seeds averaged per trace, machine bootstrap [95 % interval]:

| model | names | compare: right switch | k* 7-8 | J trigger (2 257 swaps) | J response (1 121 swaps) |
| --- | --- | ---: | ---: | ---: | ---: |
| M3-S, 6 couples held out | held couple | 0.973 [0.966; 0.979] | 0.972 [0.962; 0.980] | 0.964 [0.951; 0.976] | 0.971 [0.961; 0.981] |
| M3-S, 6 couples held out | seen couple | 0.990 [0.986; 0.993] | 0.992 [0.986; 0.997] | 0.982 [0.969; 0.991] | 0.987 [0.979; 0.994] |
| M3-S, 6 couples held out | held minus seen | -0.017 [-0.022; -0.012] | -- | -0.017 [-0.027; -0.010] | -0.016 [-0.023; -0.009] |
| M3-S of R1 (reference) | held minus seen | -0.002 [-0.005; 0.000] | -- | -0.001 [-0.006; 0.004] | -0.001 [-0.007; 0.004] |

- Breakdown by seed (compare, held / seen): seed 0 1.000 / 0.997, seed 1 0.994 / 0.991, seed 2 0.925 / 0.981.
  J held, by seed: trigger 0.992, 0.984, 0.925; response 0.995, 0.976, 0.918. The gap is carried by seed 2; seeds
  0 and 1 show none.
- Reading, as written before the run. A couple table would fall far below seen on held couples; the network does
  not: on six couples it never saw, it switches at the right place 97 times in 100 and links both fields 96 to 97
  times in 100. The gap to seen couples is small but not zero (-1.7 points, interval clear of 0), and it sits in one
  seed of three. The reference shows that renaming alone costs nothing (-0.2 point). So M3-S links each name on its
  own, mostly; seeing a couple helps one seed a little. This answers the register's gap "learned equality or a
  36-cell table" for this bench: not a table. It does not test new names (a seventh event), which one-hot inputs
  cannot represent.
