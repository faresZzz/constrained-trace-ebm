# Milestone 2 journal

Frozen settings, sample sizes and dated deviations from the milestone-2
protocol (`PROTOCOLE_JALON_2_2026-11-24.md`, committed in 26cbb97). One dated
entry per event; nothing is edited after the fact.

## 2026-11-24 -- decisions of the author (15:23 UTC) before step 1

- The author kept the two recommendations of the step-1 presentation ("ok on garde tes recommendations"):
  D14 the valid traces of the repair registry are the milestone-1 corpus traces (the option-E registries of the
  split, the law M3 learned to judge), not a uniform draw in Sat_S; D15 G2 is required only if the pairs cover at
  least half of the dev machines (10 of 19), for the trigger and for the response separately, otherwise G2 is
  reported and not required. The former criterion ("a perfect solver gets a lower bound above 0") was empty: the
  bound is 1 as soon as one pair exists.
- Both written into the protocol's decision table and its "Les données" section; constats 10 and 11 updated.
- Step 1 does not read any model on dev: dev is only counted (registry sizes, H0), as the milestone-0 dev registry
  was (precedent).

## 2026-11-24 -- step 1: exact tools, seeded checks, H0, registry counts (no model, no dev reading of a model)

- Code (written by Codex gpt-6.1-sol from a brief, `results/jalon2/step1_impl/consigne.md`; read in full by the
  reviewing thread): `exact/descend.py` (solver D instrumented: classes of the chosen neighbour, live rounds, dead
  ends, valleys, optimal success from one run; E* and exact tables; the random solver and d! N_opt / N^d; the
  dead-end rate on the exact path; solver B `round_grad` on any differentiable energy with statement 2's D(y);
  `neg_log_p_torch`; `j_rep`), `scripts/jalon2_step1.py` (fit/dev guard, registries, pairs, halves, H0),
  `tests/exact/test_descend.py`.
- Checks both ways: 28 tests pass on the real code, 16 wrong versions each caught (15 by the implementer; one added
  by the reviewing thread: optimal success counted at d0 + 1 passed every test, now caught by a corollary-2 test,
  "a run at budget T gives the same optimal flag as a fresh run at budget d0"). Two other mutants of the reviewer
  (liveness off by one, ties to the largest index) were already caught.
- Conventions taken in the code: rule of a source row = `spec_at(spec, k*)` with k* in SEEN_DELAYS on fit and
  SEEN_DELAYS + (7,) on dev, k* 10-12 dropped (D9); cells (machine, k, length); seeds STEP1_SEED = 20261124 (draws),
  HALVES_SEED = 20261125 (halves X/Y by a seeded hash of the trace id, no balancing); solver B ties use
  max - 1e-12 |max| (equal to `round_mu`'s rule for nonnegative scores).
- H0: 0 disagreements between `dp.from_spec(...).accepts` and `oracle.check` on 31 665 492 comparisons on fit and
  11 853 594 on dev (deadlines 4-12; exhaustive at length 5, random at 22 and 30, every registry trace, and the
  neighbours of 5 330 fit / 5 939 dev registry traces before the 300 s cap per split). Constat 9 closed.
- Counts at 2 000 draws per cell (accepted distinct): fit 382 424, dev 84 824; empty cells fit 86 / 1 010, dev 25 /
  190, nearly all at k = 4 or 5. Probe on six fit machines with empty cells: walks of harmful steps from valid
  traces reach d_S = 1 at most on one machine (almost every trace valid, |Sat| near 6^(0.975 T)); the empty cells are
  a property of the machines, not of the draw. c not fixed: question to the author.
- Pairs over the whole candidate pool: trigger 92 503 (100 fit machines) / 21 903 (19 dev); response 128 061 (101)
  / 13 668 (19). D15 coverage met on dev for both; to be recounted on the registry once c is fixed.
- Scope incident reported to the author: while inspecting file formats, the implementer printed part of one
  `roots.json` record of test_structural (a machine description, no trace). Nothing of that split was judged or
  counted; test_structural is no longer the sealed set (D10).
- Run: `scripts/jalon2_step1.py --workers 6`, 31 min 32 s on the Mac.

## 2026-11-24 -- decision of the author (17:06 UTC) and the frozen registries

- The author chose option A ("oui on va faire le choix a"), D16: cells that cannot be filled stay as they are; each
  (machine, k, length) cell takes at most c = 20 traces, fewer if it cannot; the empty cells are listed in the
  report; for G1, a machine's score is the equal-weight mean over the k in 2..5 it has. Written into the protocol
  (decision table, the gate, constats 11 and 13).
- Freeze (`scripts/jalon2_step1.py --freeze`, 4 min 40 s): per cell, the first c candidates in the order of
  sha256("20261124|freeze|" + trace id). Fit: 16 634 traces, 782 / 1 010 cells full, machines per k 101 / 100 / 98 /
  92 / 78, halves X 8 194 / Y 8 440, fingerprint 2d1194d931307cefd385aa85b592143612bdd049742fe6a9e083743e58183772.
  Dev: 2 911 traces, 137 / 190 cells full, machines per k 19 / 19 / 18 / 16 / 14, halves 1 453 / 1 458, fingerprint
  3d98eea588bef37439818d78707e749919d94fdee96e161afddc3db07a7fa7b4. Empty cells listed in `results/jalon2/step1/freeze.json`.
- Pairs recounted on the frozen registries: fit trigger 3 481 (100 machines), response 5 558 (101); dev trigger
  1 173 (18 machines), response 777 (18). D15: G2 is required for both.
- Tests: 31 in `tests/exact/test_descend.py` pass; the freeze is checked both ways (independent of the list order,
  min(c, available) per cell; a list-order freeze and a full-cells-only freeze are each caught).

## 2026-11-24 -- decisions of the author (17:20 UTC) and the sealed-set seed, before any draw

- The author kept both recommendations of the step-2 presentation ("oui on suite tes recommendations"):
  D17 the sealed machines are the held-out roots (`test_structural` shape: registry then free held-out) of a new
  `build()` run, the same law as the milestone-1 test_structural; the train-shape roots of that run are discarded
  unread. D18 a new held-out root is dropped, without replacement, if its fsm_hash equals that of any of the 180
  corpus_j1 roots or if its descriptor lies within d_near = 0.26920438957475995 (`descriptor_distance <= d_near`,
  corpus_j1 scalers from its own pilot pool) of any of them; the number dropped goes to this journal.
- Sealed-set seed, written here before the draw: SEALED_SEED = 20261126, passed unchanged to
  `build.build(SEALED_SEED, ..., n_candidate_roots=4000)` with every other argument at its milestone-1 value. Nothing
  else is new: option E with jalon1.SEED = 20261116 (n_fit 12, n_eval 4), the repair registry with dev's
  conventions (rules at SEEN_DELAYS + (7,), STEP1_SEED, HALVES_SEED, c = 20, the step-1 freeze order).
- Same-generator check, run beside the draw: `build.build(20260808, <scratch>, n_candidate_roots=4000)` must give
  data files byte-identical to corpus_j1 (`materialized_file_hashes` of its manifest). If it does not, the draw is
  not used and the author is told.
- Only counts and fingerprints of the sealed set are written (machines kept and dropped, traces, empty cells, pair
  coverage). Its reading goes through a lock: the arm retained on dev is declared before the first read and cannot
  change; each (arm, seed) is read once (D13).

## 2026-11-24 -- step 2 code, before the draw (no model, sealed set not drawn yet)

- Code (written by Codex gpt-6.1-sol from `results/jalon2/step2_impl/consigne.md`; read in full by the reviewing
  thread): `exact/sealed.py` (D18 `near_filter`, `j1_scalers` with the corpus_j1 pilot-pool hash checked, the lock
  `declare` / `read_once` / `load_sealed`), `scripts/jalon2_step2.py` (`repro`, `draw`, `seal`),
  `tests/exact/test_sealed.py`; `scripts/jalon2_step1.py` accepts a `sealed` split with dev's conventions, and its
  disk guard still serves fit/dev only.
- Changes by the reviewing thread: `load_sealed` checks the sha256 of both frozen files (repair registry and pair
  registry) before recording the read and serves both, so G1 and G2 come from one read per arm and seed (a
  registry-only check is a caught mutant); the per-machine draw is one function, `repair_pool`, which leaves a
  source-less (machine, length) empty and counts it instead of raising.
- Checks both ways: 13 tests in test_sealed.py (19 mutants caught) and the 31 of test_descend.py pass. Same-path
  check (`results/jalon2/step2_impl/check_dev.py`): `repair_pool` + the freeze on corpus_j1 dev gives 2 911 traces,
  fingerprint 3d98eea5... equal to step 1's frozen dev registry, pairs 1 173 / 777 on 18 machines; with the fit
  convention (no deadline 7) it gives 2 908 traces and another fingerprint (93aa2bc9...): caught.

## 2026-11-24 -- step 2 run: same-generator check, the draw and the sealed registries (no model)

- Run: `results/jalon2/step2_impl/run_step2.sh` (detached, nohup caffeinate), launched 17:55 UTC after commit 0a981e9.
- Same generator: `build(20260808, n_candidate_roots=4000)` with today's code gives roots.json, specs.json,
  pairs.json and registry.json byte-identical to corpus_j1 (4 780 s). The draw is used.
- Draw: `build(20261126, n_candidate_roots=4000)`, 4 570 s, 180 roots (train 120, discarded unread; held-out 60).
- D18: 0 identical, 0 near; 60 machines kept. Aggregate check: the nearest corpus_j1 machine is at descriptor
  distance 0.285 at least (median 0.326), above d_near = 0.269.
- Sealed registries (dev's conventions, c = 20): 10 023 traces, 469 / 600 cells full, 40 empty, no source-less
  length; machines per k 60 / 60 / 60 / 56 / 49; halves X 5 068 / Y 4 955. Pairs: trigger 2 620 (57 machines),
  response 2 274 (59). Fingerprint (sorted ids) 8620da7a0fd583f1f96bcf0bc65a86fe50ea9bc2d45f9937cf54e45e05d8cd4a;
  files: registry_sealed.json e513630da677e37299614a773ae69cea720f70f8892fd1c67c2a6d21561621d0, pairs_sealed.json
  4678b3cc10708411aafc7ac5d2a53fe87ef3eb9a27ee2cda2f3cd7c9d2071c13 (`results/jalon2/step2/freeze.json`). The data
  stay in `data/corpus_j2_sealed/` (gitignored), reproducible from the seed and this commit.
- From here on the sealed set is read only through `sealed.load_sealed` (lock: retained arm declared first, each
  arm and seed once). No lock file exists yet.

## 2026-11-25 -- decision of the author (10:08 UTC) before step 3

- D19: the rule-blind control (M3-S-sans-règle) is coded and fit-tested at step 3, but trained (fit only, three
  seeds, from the milestone 1 `m3s_blind` weights) only after the arm is retained on dev, with that arm's recipe,
  as the protocol's text says. The gate does not need it: its level (0) is proved (statement 5). Not chosen: a
  blind version of every arm trained before dev (9 more runs).
- Starting weights: `results/jalon1/r1_train/m3s_s{0,1,2}.pt` (seed i to seed i); blind control
  `results/jalon1/r1_train/m3s_blind_s{0,1,2}.pt`.
- Codex has no quota until 27/11: step 3 code is written by a Claude (Sonnet) agent from
  `results/jalon2/step3_impl/consigne.md`, and the whole diff is read by the reviewing thread.

## 2026-11-25 -- step 3 code (no dev read)

- Code (Claude Sonnet agent, from `results/jalon2/step3_impl/consigne.md`; whole diff read by the reviewing thread):
  `src/constrained_trace_ebm/jalon2_arms.py` (M3 on solvers D and B, A1 pairs, A2 labels and phases, A3 soft traces,
  FIT-only training from the milestone 1 weights, blind control), `scripts/jalon2_step3.py` (`fit-test`),
  `tests/test_jalon2_arms.py`. No existing file changed.
- Found at review and fixed: `m3_table` kept one feature cache across calls, so from solver D's second round on
  every neighbour was scored with the states of the first round's traces. The first version is kept as the
  `shared_cache_table` mutant, caught by the table test (which now calls one table on several traces). Added: the A3
  one-hot prefix must start an optimal repair of a0 (brute force; mutant "prefix copied from a0" caught); A2 starts
  from the A1 checkpoint of the same seed (`--init`), as the protocol says.
- Checks both ways: 32 tests in test_jalon2_arms.py, 16 mutants caught; tests/exact and test_jalon1_r1.py pass (261).
- Smoke on 2 FIT machines: M3-S already ranks every A1 pair correctly at step 1 (accuracy 1.0, loss 0.003), as
  statement 6 leaves possible: A1 is one-gesture judging, which M3-S learned at milestone 1.

## 2026-11-25 -- reading asked by the author: Balestriero, LeCun, Varaku, "Counterfactual World Models" (arXiv 2611.24778)

- Main text read in full (appendices not read). No change to the protocol. For the report (to evaluate, not adopted):
  their theorem 2.2 (factual training leaves the cross-action coupling free) is the continuous cousin of statement 6
  (valid/faulty labels admit a perfect fit that repairs nothing beyond one gesture); their table 1 (structure or a
  simulator is needed) maps onto the arms (A1 bets on generalization; A2 and A3 use the exact judge); their
  interaction ratio, computable only with paired outcomes or a simulator, parallels the exact-path dead-end rate of H5.
  Their residual-reuse method needs smooth, separate channels and fails at leaps and contacts: it does not apply to
  discrete traces (the sink is a contact).

## 2026-11-25 -- step 3 fit test, two passes, and an A2 grid written before it is run (no dev read)

- Pass 1 (seed 0, share 0.5, 2 machines x 2 000 steps, 32 x 6 000; A2 3 phases; A3 soft weight 1): A1 leaves M3-S
  where it is (A1 pairs ranked 100 % from step 1); A2 ranks its own pairs at 49-54 % (they are 1.8 % of the new
  pairs); A3 soft R2 0.96 (2 machines) / 0.85 (32), milestone 1 pairs down to 0.906 on 2 machines.
- Pass 2 (`--balance-new`, more rows; A3 soft weight 0.3): A2 ranks 78-79 % of its pairs; A3 keeps the milestone 1
  pairs (>= 0.969) with soft MSE 1.37 / 2.84.
- Fit diagnostic (`fit-descend`, solver D, 400 FIT registry rows of the 32 fit-test machines, seed 0), optimal success
  mean over k = 2-5 / success: A0 0.34 / 0.77, A1 0.43 / 0.84, A2 pass 1 0.25 / 0.68, A2 pass 2 0.04 / 0.28 (valleys
  75 -> 278), A3 0.33-0.34 / 0.68-0.69; blind: A0 0.07 / 0.37, A1 0.11, A2 0.08, A3 0.11. A2 as first set hurts
  descent on its own training machines, more so with more A2 pairs. Reading: with the scale term (alpha 1e-2) valid
  and faulty traces settle about one margin (0.5) apart; A2 asks a ladder among faulty traces, 0.5 per rung.
- A2 grid, fixed now, before running it: from the pass-1 A1 checkpoint (32 machines), 6 000 steps, 3 phases, 256 rows
  per collection, seed 0; G1 unbalanced share 0.5 margin_new 0.1; G2 balanced 0.5 / 0.1; G3 balanced 0.2 / 0.5; G4
  balanced 0.2 / 0.1. Criterion: solver D optimal success, mean over k = 2-5, on 400 registry rows of the next 32 FIT
  machines (held out from the fit test, `--skip 32`), A0 and A1 read on the same rows. A2 takes the best grid point;
  if none beats A1, A2 still takes its best point and the report says A2 did not help on fit.
- A2 grid result (held-out FIT machines 33-64, 400 rows, solver D, optimal success mean over k = 2-5 / success /
  valleys): A0 0.340 / 0.80 / 68, A1 0.415 / 0.86 / 45, A2 pass 1 0.225, pass 2 0.058, G1 0.270 / 0.81 / 66,
  G2 0.039 / 0.41 / 227, G3 0.115 / 0.45 / 214, G4 0.127 / 0.59 / 152. No grid point beats A1; by the rule written
  above, A2 takes G1. The better A2 fits its own pairs (G2 0.86, G4 0.76, G1 0.56), the worse D descends: the margin
  reading is not enough. Likely mechanism: each A2 pair pushes down one faulty trace u and nothing below it, so u
  becomes a valley where D stops. A change to A2 itself is the author's to decide (asked 25/11).

## 2026-11-25 -- decision of the author (12:11 UTC): D20, a fifth learned arm, A2-ladder

- D20: A2 stays as written (its best fit point G1) and an arm A2-ladder is added before any dev read. Same solver runs
  and same trigger as A2 (each live round that ends badly), but the label is the whole exact repair from the current
  trace a_j: an optimal path a_j = c_0, c_1, ..., c_d (each c_{i+1} a useful neighbour of c_i, drawn uniformly, c_d
  valid), with the pairs E(c_{i+1}) + m < E(c_i) for every rung (tier "a2l"), plus A2's own pair E(c_1) + m < E(b*)
  (tier "a2"). Starts from A1, as A2. Reason: on fit, every A2 lesson pushed one faulty trace down with nothing below
  it and the solver stopped there (valleys 68 -> 227).
- Fit grid for A2-ladder, fixed now: from the pass-1 A1 checkpoint (32 machines), 6 000 steps, 3 phases, 256 rows per
  collection, seed 0, unbalanced, share 0.5; L1 margin_new 0.1; L2 margin_new 0.5. Same criterion and held-out rows
  as the A2 grid (`--skip 32`). Learned arms are now A1, A2, A2-ladder, A3 (+ the rule-blind control); the retained
  arm rule of the protocol is unchanged, with A2-ladder costed like A2.
- A2-ladder grid result (same held-out rows; optimal success mean over k = 2-5 / success / valleys): L1 (margin 0.1)
  0.201 / 0.62 / 142; L2 (margin 0.5) 0.356 / 0.91 / 28; beside A0 0.340 / 0.80 / 68, A1 0.415 / 0.86 / 45, A2 (G1)
  0.270 / 0.81 / 66. By the rule written above, A2-ladder takes L2. The rungs remove most valleys (28, the fewest of
  all arms) and give the highest success at budget T, but shorter repairs stay below A1's on fit.
- Settings carried to step 4 (all from the A1 or M3-S weights of the same seed, 3 seeds, FIT only): A1 share 0.5,
  margin 0.5; A2 = G1 (unbalanced, share 0.5, margin_new 0.1, 3 phases, 256 rows); A2-ladder = L2 (unbalanced, share
  0.5, margin_new 0.5, 3 phases, 256 rows); A3 soft weight 0.3, soft traces 4 096 per 32 machines (default law).
  Step count for the full runs: set by the timed pilot of step 4. Not yet run: solver B on fit (A3's own solver).

## 2026-11-25 -- step 4: scale to all FIT machines and the timed pilot, written before it is run (no dev read)

- Full runs use all 101 FIT machines that have registry rows (16 634 rows). Settings that were counted per machine
  at step 3 keep their density per machine: A3 soft traces 4 096 per 32 machines -> 12 928; A2 and A2-ladder rows per
  collection 256 per 32 machines -> 808 (else the A2 pairs would be diluted three times among the A1 pairs, which
  also grow with the machines, and the fit grid's mix would not be the one carried). Everything else as carried
  from step 3 (shares, margins, phases 3, soft weight 0.3).
- Step count of the full runs: 20 000, the milestone 1 precedent; it is also about 6 000 x 101 / 32 = 18 937, the
  same number of passes over each machine's data as the fit test. The pilot only times it.
- Pilot: seed 0, all 101 FIT machines, 2 000 steps (one tenth), the four arm kinds at once (A1, A2, A2-ladder, A3)
  as four processes, to time the per-step cost, the A2 collections (808 rows) and the A3 soft draw (12 928). A2 and
  A2-ladder start from the step 3 A1 checkpoint (32 machines): timing only, the pilot checkpoints are not results.
- Pilot result (four processes at once on the M2, 15:18-15:51 UTC): A1 setup 5 min, 0.17 s/step; A3 setup (12 928
  soft traces, none rejected) 8 min, 0.35 s/step; A2 and A2-ladder setup with the first collection 15 min, each
  later collection of 808 rows about 6 min, steps as A1. On fit, after 2 000 steps from the 32-machine A1: A1 pairs
  ranked 100 %, A2 pairs 34-54 %, A2-ladder rungs 60 %; A3 milestone 1 pairs >= 0.98. Timing only.
- Full runs launched 15:52 UTC, detached (`results/jalon2/step4/run_full.sh`, `nohup caffeinate`): A3 x 3 seeds from
  M3-S, and per seed a chain A1 then A2 and A2-ladder at once from that seed's A1. Up to nine processes on eight
  cores. Estimate from the pilot: A1 about 1 h, A3 about 2 h, A2 and A2-ladder about 1.5 h after A1; all done in
  about 3 to 3.5 h. Free (Mac). Then, on fit only: solver B for each arm, beta in {1, 2, 4, 6} (protocol), before dev.
- `fit-descend` gains `--solver b --beta` (solver B with M3, `round_grad` on `m3_energy_q`), for the beta choice.
- Solver B smoke (20 rows of FIT machines 33-64, step 3 A3 checkpoint, beta 6): optimal 1 of 20, none at k = 1;
  the exact -log P at beta_S repairs 20 of 20 on the same rows (theorem 4.4), so the solver code is sound and the
  weakness is the learned energy's (`results/jalon2/step4/b_smoke/`).
- Fit read after the full runs, rule fixed now (before any of it is run): 200 registry rows drawn (seed 20261125)
  from all 101 FIT machines, the same rows for every checkpoint; A0 (milestone 1 M3-S) and the four learned arms,
  3 seeds each. Solver D once; solver B at beta 6 for every arm, and at beta 1, 2, 4 for the arms without soft
  supervision (A0, A1, A2, A2-ladder). Each of these arms takes the beta with the best optimal success, mean over
  k = 2-5 (D16 weighting), pooled over its three seeds; ties go to the larger beta (closer to the protocol's 6).
  These are training machines: the read only fixes beta; it measures nothing for the gate.

## 2026-11-25/26 -- step 4 run: full trainings and the fit read (no dev read)

- Full runs 15:52-17:58 UTC, no error: A1, A2, A2-ladder, A3 x seeds 0-2, 20 000 steps, 101 FIT machines
  (`results/jalon2/step4/full/`). End of training, seed 0: milestone 1 pairs and A1 pairs ranked 100 %; A2 pairs
  64 % (A2), 67 % and rungs 76 % (A2-ladder); A3 milestone 1 pairs >= 0.984, soft MSE 2.76.
- Fit read 17:59-18:09 UTC (`results/jalon2/step4/fit_read/`, `summarize_fit_read.py`, `fit_read_summary.json`):
  200 rows of the 101 training machines, optimal success mean over k = 2-5 pooled over 3 seeds, solver D:
  A0 0.290, A1 0.393, A2 0.103, A2-ladder 0.143, A3 0.039 (A3 also falls at k = 1: 0.906). Seeds spread widely
  (A1 0.18 / 0.47 / 0.53; A0 0.23-0.35).
- Solver B: every learned arm at every beta is at 0.000-0.005 (k = 2-5) and <= 0.05 at k = 1, while the exact
  -log P repairs 20 of 20 smoke rows. By the rule written before the read, beta: A0 6, A1 4, A2 6, A2-ladder 6;
  the differences are within one or two rows, so the choice carries no information.
- Check of the gap with step 3 (same 200 rows, solver D, `results/jalon2/step4/fit_read_step3ck/`): the step 3
  seed 0 checkpoints (32 machines, 6 000 steps) give A1 0.432, A2 (G1) 0.210, A2-ladder (L2) 0.400, A3 0.298 (k = 1:
  1.0), against the full seed 0 runs A1 0.472, A2 0.082, A2-ladder 0.194, A3 0.023. A1 holds; the three arms that
  push on faulty traces lose most of their descent with the step 4 scale-up (20 000 steps, 808 rows, 12 928 soft
  traces), even on their own training machines. The settings fixed on fit did not carry to the full runs; which
  factor (steps or density) is not known yet. Proposed to the author: a 6 000-step run of every arm on the 101
  machines, the step count kept per arm by fit descent on these rows (rule to be written before that run).

## 2026-11-26 -- decision of the author (23:40 UTC on 25/11): a 6 000-step run, rule written before it is run

- Captain approved the 6 000-step run, at night. Every arm (A1, A2, A2-ladder, A3) x seeds 0-2 on the 101 FIT
  machines, 6 000 steps (the step 3 count), everything else as in the 20 000-step runs (808 rows per collection,
  12 928 soft traces, same shares, margins, phases): only the step count changes. A2 and A2-ladder start from the
  6 000-step A1 of the same seed, as at step 3. Output `results/jalon2/step4/full6k/`.
- Then solver D on the same 200 FIT rows. Rule: each arm keeps the step count (6 000 or 20 000) with the better
  optimal success, mean over k = 2-5, pooled over its three seeds; a tie keeps 20 000 (the milestone 1 precedent).
  An A2 or A2-ladder kept at 6 000 starts from A1 at 6 000, whatever A1 keeps; the report says so. Solver B is not
  read again unless an arm moves above 0.05 there (it was at most 0.005). Still no dev read.
- The fit read in `run_full6k.sh` used a BSD `xargs -I` form that fails (replacement too long, found by a dry run
  after launch); it runs from `run_fit_read6k.sh` instead, which waits for the trainings. Same rows and command.
- 6 000-step runs 23:41-00:40 UTC, no error; fit read 00:40-00:43 (`results/jalon2/step4/full6k/`, `fit_read6k/`,
  `choose_steps.py`, `steps_choice.json`). Same 200 rows, solver D, optimal success mean over k = 2-5 pooled over 3
  seeds (per seed in brackets), 20 000 -> 6 000 steps: A1 0.393 [0.47 0.18 0.53] -> 0.287 [0.21 0.20 0.45];
  A2 0.103 -> 0.273 [0.29 0.11 0.42]; A2-ladder 0.143 -> 0.275 [0.23 0.29 0.30]; A3 0.039 (k = 1: 0.906) -> 0.426
  [0.42 0.35 0.50] (k = 1: 1.0). A0 0.290 [0.35 0.23 0.29].
- By the rule written before the run, the arms read on dev at step 5: A1 at 20 000 steps (`step4/full/a1_s*.pt`);
  A2, A2-ladder and A3 at 6 000 steps (`step4/full6k/{a2,a2l,a3}_s*.pt`), A2 and A2-ladder from the 6 000-step A1.
  So the factor was the step count: longer training on the faulty-trace objectives wears descent down. Solver B
  is not read again (no arm reran above 0.05 on B; beta as fixed above). Step 4 is done; dev not read.

## 2026-11-26 -- step 5: code and analysis rules, written and committed before the dev read

- Code (written by this thread; Codex has no quota until 27/11): `scripts/jalon2_step5.py` (`read` one checkpoint,
  `controls` the model-free rivals, `analyse`, `time-fit`; a `--fit-machines N` smoke mode that never names dev),
  `src/constrained_trace_ebm/jalon2_read.py` (the statistics), `tests/exact/test_jalon2_read.py` (10 checks, each with
  a defective version that fails: pooled G1, unpaired bootstrap, gate passing at the judge's level 0, choice
  ignoring ties, AUROC without half ties, Spearman without average ranks, H5 signs, statement 1 read on the first
  round only, fault kind that forgets refused gestures, a constant predictor made undefined). Run: `results/jalon2/step5/run_read.sh dev`.
- Read: the checkpoints of `steps_choice.json` (A0 `jalon1/r1_train/m3s_s*`, A1 `step4/full/a1_s*` at 20 000 steps,
  A2, A2-ladder, A3 `step4/full6k/*_s*` at 6 000), on the frozen dev registries of step 1 (fingerprint 3d98eea5...
  checked before any row is read): 2 911 traces, 19 machines; pairs trigger 1 173, response 777 (D15: G2 required
  for both). Solver D on every row (budget T; success at d inferred from the same run, corollary 2); solver B at
  beta 6 for every arm and also at 4 for A1 (fit choice, step 4); on half X the exact-path rates and two energies.
- Rules fixed here, before the read. Where the protocol is silent, the R1 precedent (`bascule.machine_bootstrap`):
  each machine its own value first, mean over machines, 2 000 draws of machines, seed 0, percentiles 2.5 / 97.5,
  paired comparisons on the same draws.
  1. Seeds are averaged per trace (mean of the three indicators).
  2. G1: a machine's score is the equal-weight mean over the k in 2..5 it has of its trace means (D16); the
     statistic is the mean of the 19 scores; G1 passes iff the lower bound > 1e-12 (the judge's level is 0,
     statement 4; random is lower, statement 3).
  3. G2, per field: per pair, the seed mean of [optimal under S and optimal under S'] (solver D, same checkpoint);
     per machine the mean over its pairs; the mean over the covered machines (18 each); passes iff lower bound >
     1e-12 (the rule-blind level is 0, statement 5).
  4. Retained arm: among the arms passing G1 and both G2, the largest G1 mean is "best"; another passing arm ties
     if the paired difference best minus it has a lower bound <= 1e-12; among the tied, the cheapest in the
     protocol's order A0, A1, A3, A2, then A2-ladder (A2's collection plus the rungs). If no arm passes, none is
     retained and the author decides what step 6 reads (D13 reads every arm once anyway).
  5. H4, solver D: per arm, k = 1 score minus the far score (paired per machine); A2 and A2-ladder minus A1, far
     and at k = 1. H4, solver B (beta 6): each arm minus random (d! N_opt / N^d per trace, same statistic), A3 minus
     each other arm. A sign is read from its interval (contains 0: undecided).
  6. H5 (D11): units (machine, arm, seed, k in 2..5) over the 15 checkpoints, kept with at least one X and one Y
     trace; impasse = mean over the X traces of the dead-end rate on the exact path (definition 3, exact path = D
     on d_S); detection = AUROC between E(a0) and E(end of that exact path) over the X traces, ties counted 1/2;
     success = optimal success of D on the Y traces. Spearman over all units (average ranks); machine bootstrap of
     |rho_impasse| - |rho_detection| and |rho_impasse| - |rho_k|. A predicts both > 0; B predicts the first
     contains 0 or the second <= 0. A constant variable has rho = 0: the FIT smoke run (3 machines, every arm)
     gave E(a0) > E(repair) on all 216 X traces of k >= 2 per checkpoint, so detection is 1 on every unit, as the
     protocol expected ("des bras qui détectent tous presque parfaitement") and ranks nothing.
  7. Original H5 (seeded control): failure at budget d iff a non-useful step or a valley among the first d rounds
     of the budget-T run; must agree on 100 % of the rows of every checkpoint.
  8. Reported, not gates: success at T, quality (Hamming / d on successes), cost (evaluations and seconds per
     success), dead-end and valley rates at T, first dead-end round, breakdowns (length, seen deadlines vs 7, kind
     of fault of a0 by the exact judge: refused, never, deadline), each seed alone, the gap to the ceiling 1, the
     retained arm minus E_conf, the controls (exact d_S and judge with D, random, E_beta 6 and E_conf with D, exact
     -log P with B at beta_S = ln|Sat_S| + 1 and at 6, J_rep of the exact energies).
  9. Not in this read: measure 7 (the milestone 1 detection AUROC per kind of fault, per arm) goes through the
     milestone 1 evaluator, run after this read on the same checkpoints (A0 has it from milestone 1); the
     rule-blind control is trained after the choice (D19).

## 2026-11-26 -- step 5: the dev read (after commit a3e1fcd)

- Run 14:43-16:39 UTC, 60 read parts and 4 control parts, every exit 0 (`results/jalon2/step5/run_dev.log`,
  `dev/analysis.json`; the part files stay local). 2 911 traces, 19 machines; statement 1 at budget d agrees on
  100 % of the rows of the 15 checkpoints (seeded control passes).
- Controls (far = mean over k = 2..5, machine scores, D16): exact d_S 1.000, judge 0.000 (k = 1: 1.000), random
  0.001, E_beta 6 1.000, E_conf 0.811 [0.759, 0.857]; exact -log P with B 1.000 at beta_S, 1.000 at 6; J_rep of the
  exact energies 1 / 1.
- Gate, solver D, seeds averaged per trace, far optimal success [95 % interval] and J_rep trigger / response:
  A0 0.335 [0.286, 0.400], 0.245 [0.183, 0.309] / 0.316 [0.209, 0.429]; A1 0.380 [0.332, 0.430], 0.230 / 0.291;
  A2 0.284 [0.235, 0.351], 0.243 / 0.308; A2-ladder 0.336 [0.293, 0.392], 0.273 / 0.310; A3 0.408 [0.348, 0.465],
  0.211 [0.151, 0.270] / 0.301 [0.189, 0.414]. Every arm passes G1 and both G2 (every lower bound > 0).
- Choice (rule 4 above): best A3; paired A3 minus A0 +0.073 [-0.034, 0.153], minus A1 +0.028 [-0.053, 0.098], minus
  A2-ladder +0.072 [-0.014, 0.147] tie; minus A2 +0.124 [0.032, 0.199] does not. Tied: A0, A1, A3, A2-ladder; the
  cheapest is A0. **Retained arm: A0** (M3-S as it leaves milestone 1). Gap to the ceiling 0.665 [0.600, 0.714];
  A0 minus E_conf -0.476 [-0.528, -0.417].
- H4, solver D: k = 1 minus far, every arm well above 0 (A1 0.619 [0.569, 0.667]): A's prediction (no drop) is
  contradicted, B's first prediction (a drop from k = 2) holds. A2 minus A1 far -0.096 [-0.131, -0.059]
  (contradicts B: A2 below A1); A2-ladder minus A1 -0.045 [-0.087, 0.004] undecided; at k = 1 both within 0.002 of
  A1 (B's "close at k = 1" holds).
- H4, solver B (beta 6): every arm 0.004-0.012 far, random 0.001; arm minus random above 0 for A0, A1, A2, A3
  (A2-ladder undecided) but by 0.003-0.011; A3 minus the others between -0.001 and +0.008. Neither B's "A3 clearly
  above" nor A's "A1 suffices with B" holds: no learned energy guides solver B.
- H5 (855 units, 19 machines): rho(impasse on X, success on Y) -0.807 [-0.849, -0.753]; rho(detection) -0.048
  [-0.100, -0.005]; rho(k) -0.704 [-0.740, -0.660]. |rho_impasse| - |rho_detection| 0.759 [0.674, 0.821] and
  |rho_impasse| - |rho_k| 0.103 [0.036, 0.164]: both above 0, A's prediction holds. Detection is not constant on
  dev (it was on the FIT smoke run).
- Reported: A0 per k 0.999 / 0.602 / 0.342 / 0.147 / 0.093; success at T 0.733; quality 1.52 x d; A3 per k 0.996 /
  0.675 / 0.440 / 0.313 / 0.188. Seeds one by one: A1 0.378 / 0.212 / 0.551, A3 0.405 / 0.380 / 0.439. Unseen
  deadline 7 is not below the seen ones for any arm (A0 0.306 vs 0.349, A3 0.420 vs 0.413).
- Next: the rule-blind control with A0's recipe is milestone 1's `m3s_blind_s*` as they are (D19: A0 trains
  nothing); its dev read and measure 7; then step 6 waits for the author.

## 2026-11-27 -- step 5, end: the rule-blind control and measure 7 on dev (the author's go, 26/11 23:50 UTC)

- The author approved both night runs and the opening of the sealed set ("ok pour cte dit lui de continuer").
- Rule-blind control (D19; A0 trains nothing, so milestone 1's `m3s_blind_s*` as they are), dev, 23:51-00:48 UTC
  (`run_blind.sh`): far optimal success 0.058 [0.039, 0.077]; J_rep 0 / 0 on every pair and seed, as statement 5
  proves; solver B 0.000. A0 minus blind, far: +0.277 [0.223, 0.350]: most of A0's repair needs the rule.
- Measure 7 (`run_m7.sh`, milestone 1 evaluator on dev, 00:48-00:51): detection AUROC per corpus tier t1 / t2 / t3
  at least 0.95 for every arm and seed (A0 0.989-1.000). The milestone 1 delay measure ("right", main registry)
  keeps A0's level for A1 (1.000 / 1.000 / 0.864), A2 (1.000 x 3), A2-ladder (1.000 / 0.999 / 0.996), against A0
  0.999 / 0.992 / 0.958; A3 loses part of it (0.674 / 0.750 / 0.704): the soft regression wears down the rule
  reading that milestone 1 established. Reported, not a gate.

## 2026-11-27 -- step 6 code, before the sealed read

- `scripts/jalon2_step6.py` (this thread): rebuilds the sealed rules by step 2's own path and, before any lock
  entry, rebuilds the repair registry from them and checks its fingerprint against `step2/freeze.json` (passed
  without opening the sealed files); declares A0 in `results/jalon2/step6/sealed_lock.json`; then serves each
  (arm, seed) once through `sealed.load_sealed` in the order A0 s0-s2, A1, A2, A2-ladder, A3, the rule-blind
  control, the model-free controls; 8 spawned workers per read (fork crashes on macOS: caught by the FIT smoke
  run, before any sealed read); the dev analysis code unchanged. D15 on the sealed set: G2 required if a field
  covers at least 30 of the 60 machines (57 and 59: required). The gate reads A0 (the declared arm); the choice
  the analysis recomputes is reported, not used. Smoke run: the whole chain on 1 FIT machine, no lock written.

## 2026-11-27 -- step 6: the sealed read (after commit be088c3)

- Run 01:17-08:44 UTC (`results/jalon2/step6/run_sealed.log`, `sealed/progress.jsonl`): rules rebuilt and the
  registry fingerprint matched before the lock; A0 declared; 19 reads, each (arm, seed) once in the lock
  (`step6/sealed_lock.json`), 8 parts each, no error. 10 023 traces, 60 machines; statement 1 at budget d agrees on
  100 % of the rows of the 18 checkpoints.
- Controls: exact d_S 1.000, judge 0.000, random 0.001, E_beta 6 1.000, E_conf 0.805 [0.782, 0.828]; exact -log P
  with B 1.000 (beta_S) and 1.000 (6); J_rep exact 1 / 1. Rule-blind: far 0.082 [0.068, 0.096], J_rep 0 / 0 (statement
  5), B 0.000.
- **Gate on the declared arm A0**: G1 far optimal success 0.351 [0.327, 0.376] > 0; G2 J_rep trigger 0.262 [0.231,
  0.296] (57 machines), response 0.300 [0.261, 0.343] (59). Both clauses pass. Sentence allowed by the protocol:
  "L'énergie apprise se descend au-delà d'un geste sur des règles et des machines jamais vues, et sa réparation
  dépend de la règle." Gap to the ceiling 0.593 [0.570, 0.615]; A0 minus E_conf -0.397 [-0.427, -0.368]; A0 minus
  the rule-blind control +0.269 [0.248, 0.292].
- Every arm passes on the sealed set too (G1 / J_rep trigger / response): A1 0.407 / 0.212 / 0.238; A2 0.293 /
  0.224 / 0.233; A2-ladder 0.315 / 0.248 / 0.247; A3 0.433 [0.403, 0.463] / 0.191 / 0.219.
- H4 on the sealed set (D13: H4 may be established here; paired over 60 machines): A1 minus A0 +0.057 [0.040,
  0.072], A3 minus A0 +0.083 [0.055, 0.110], A3 minus A1 +0.026 [-0.002, 0.052]: with 60 machines, training on
  one-gesture neighbours (A1) or on soft traces (A3) does descend further than A0, which dev's 19 machines could
  not separate (the dev tie rule kept A0; the gate reads A0 as declared). A2 minus A1 -0.114 [-0.130, -0.096],
  A2-ladder minus A1 -0.092 [-0.112, -0.074]: labels on the solver's path hurt (contradicts B's "A2 above A1"); at
  k = 1 all within 0.002. k = 1 minus far, every arm 0.57-0.71: the drop from k = 2 that statement 6 predicts for a
  judge-trained energy holds for every arm (A's "no drop" contradicted). The rule-reading cost of A3: its J_rep is
  the lowest (0.191 / 0.219, A0 0.262 / 0.300), as measure 7 on dev showed for the milestone 1 delay reading.
- H4 soft (solver B, beta 6): every arm 0.002-0.006 far, random 0.001; A3 minus random +0.005 [0.002, 0.008]. Neither
  "A3 clearly above" (B) nor "A1 suffices with B" (A): no learned energy guides solver B; the exact -log P does
  (1.000) with the same code.
- H5 (3 255 units, 60 machines): rho impasse -0.758 [-0.792, -0.720], detection -0.108 [-0.139, -0.077], k -0.691
  [-0.717, -0.664]; |rho_impasse| - |rho_detection| 0.650 [0.604, 0.693], |rho_impasse| - |rho_k| 0.067 [0.027,
  0.102]: A's prediction holds on the sealed set, as on dev.
- Next: step 7 (report, CTE page, the side-by-side demonstration).

## 2026-11-27 -- step 7: report, demonstration, figures (no model read on the sealed set)

- Report `docs/jalon2/RAPPORT_JALON_2_2026-11-27.md` (English, the milestone 1 report's layout). New numbers it
  needed, computed from the stored reads with the analysis code: paired A1 minus A0 on the sealed set +0.057 [0.040,
  0.072] (as the step 6 entry), A3 minus A1 +0.026 [-0.002, 0.052]; the empty-cell list of D16 (sealed 40 of 600,
  dev 25 of 190), in its appendix. Its numbers were checked against both `analysis.json` and this journal.
- Demonstration: `PhD_World_Models_JEPA/pages_projet/cte_calculs/jalon2_cote.py` reruns solver D on three dev
  registry traces with A0 seed 0 and with the exact energy (rule for the choice written in the script: d = 3; a: a
  deadline fault repaired optimally by all three seeds; b: a deadline fault where seed 0 stops in a valley, shortest
  such path; c: a valid but longer repair by seed 0, shortest such path). Each rerun gives back the stored dev record
  (outcome, optimal flag, round classes, steps); with the seed 1 checkpoint in place of seed 0 the check fails
  (trace b: seed 1 repairs it). Chosen: a = registry index 2510, b = 2337 (12 rounds, valley), c = 85 (4 rounds).
- Figures: `cte_calculs/jalon2_figures.py` writes the page data from the sealed part files with no model run, and
  stops unless G1 and the per-d values of each arm, the controls, the rule-blind control and the three H5 rho equal
  `step6/sealed/analysis.json`; averaging seed 0 alone (`--mutant`) stops it. Images for the site in
  `reports/figures/jalon2/`, captured from the page figures.
- The page announced gradient maps for the learned energy (sections 6 and 11); not made: the protocol's step 7 asks
  for the side-by-side repair, and solver B shows the learned gradient does not guide a repair. Said in the report
  (section 8, point 10) and on the page. Milestone 2 is closed.
- Correction to the step 6 entry, found by the number check of the report: `gap_to_ceiling` and `minus_e_conf` in
  `step6/sealed/analysis.json` are computed on `choice.retained`, which the analysis recomputes on the sealed set
  (A1), not on the declared arm A0. The step 6 entry's "gap to the ceiling 0.593 [0.570, 0.615]; A0 minus E_conf
  -0.397 [-0.427, -0.368]" are therefore A1's. A0's, recomputed with the same code and draws: gap 0.649 [0.624,
  0.673], A0 minus E_conf -0.454 [-0.482, -0.425]. The gate, G1, J_rep and every other step 6 number are unchanged
  (they name their arm). On dev the recomputed choice was A0, so the dev entry is right.

## 30/11 — audit: gate and sealed arm
- `gate` looped over the G2 summaries it was given, so a required field with no summary was skipped and the gate
  passed (`gate({"low": 0.01}, {}, {})` -> passes). It now loops over `G2_FIELDS`, needs a D15 flag for each, and a
  required field without a summary fails. Test `test_gate_real` passes; `test_gate_skips_missing_mutant` (the old
  code) fails, as it must.
- `analyse(..., retained=...)`: the sealed read reports the arm declared on dev (A0) instead of choosing again on the
  sealed set (`pick`, tests `test_pick_real` and `test_pick_rechooses_mutant`). `results/jalon2/step6/sealed/analysis.json`
  recomputed: choice A0, gap to the ceiling 0.649 [0.624, 0.673], A0 minus E_conf -0.454 [-0.482, -0.425], as in the
  27/11 correction above; nothing else changed (G1 0.3507, gate passes).
- `results/jalon1/combined_dev.json` (cited by the milestone 1 report) is now in git; the verdict files are archived
  off this machine (`evidence/`).
