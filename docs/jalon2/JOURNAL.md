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
