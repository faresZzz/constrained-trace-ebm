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
