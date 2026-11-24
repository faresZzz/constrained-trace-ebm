# Jalon 1 — gates of the implementation (steps 2 to 8 of the protocol)

Every box needs evidence (a measured number or a file:line). Rule 31: every test also fails on a broken copy.

- [x] G2 judge bound 12, M1 scale frozen at 10, corpus v2 generation unchanged
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -m pytest -q tests/test_jalon1_borne.py 2>&1 | tail -1
  EXPECT: 7 passed
  EVIDENCE: 7 passed (16/11, again 17/11 in the lot run); judge 4 800 cases = 1[k >= k*]; mutants rejected: bound left at 10, k* without +1, scale k/12, generation bound 12
- [x] G3a non-private labels (1.a) on the main path, 1.d left on corpus-v3; generator/audit tests pass
  EVIDENCE: generator/audit/tests from corpus-v3 796d957, census.py untouched; generator+census+specs 80 passed; full suite 16/11 night 1 144 passed, test_build 7 failed at reduced scale (certified 67/200), scale raised 200->800 and 60->400: test_build passes (lot run 17/11: 104 passed, 949 s)
- [x] G3b option-E corpus: k* equalised per (machine, rule) cell, fit k* 5..9 on seen delays 4,5,6,8,9, rules with k 7/10-12 out of fit, registries main + extrapolation + end stratum; tests both ways
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -m pytest -q tests/test_option_e.py 2>&1 | tail -1
  EXPECT: 11 passed
  EVIDENCE: 11 tests (DP = brute force on all walks of length 7; uniform 440/358 vs mutant 639/256; registries exact at k 1..12). Real corpus data/corpus_j1: 55 744 traces, fit 269 cells (30 out), dev main 52 (5 out), test main 169 (7 out)
- [x] G3c two-rule pairs and same-delay pairs reach training (cache, stacking, loader); tests both ways
  EVIDENCE: test_option_e: delay-only 1.0 on two-rule pairs, 0.0 on same-delay pairs; corpus-without-same-delay mutant rejected; cache reads the negative's k. Real corpus: 218 253 fit examples, pilot trained on them
- [x] G4a measure code: exact judge = 1, shifted judge = 0, best delay-only = its computed level; seeded both ways
  EVIDENCE: test_bascule 7 passed: exact 1.0, shifted 0.0, best delay-only 0.2 = computed level, constant 0.0; mutants rejected (any instead of all, tie counted valid, pooled bootstrap)
- [x] G4b C0, C1 (computed), energy by hand on the built corpus registries hit their levels
  EVIDENCE: results/jalon1/levels.json: dev main hand 1.0 / blind 0.0 / delay-only 0.2; extra 1.0 / 0.0 / 1/3; end 1.0 / 0.0 / 0.2 (C0 learned = structurally k-blind, test_controls_hide_what_they_say)
- [x] G5 M2 spec frozen in docs/jalon1/JOURNAL.md before any dev reading; M2-nombre and M2-marques differ only in the delay encoding (test both ways)
  EVIDENCE: JOURNAL.md entry 16/11 written before the first dev read; deviation out_norm dated 17/11 (divergence measured on fit/init, not dev); test_jalon1_models 8 passed incl. leaky-marks and no-out-norm mutants
- [x] G6 timed pilot (1000 steps, one seed) for M1, M2-nombre, M2-marques: time per step and memory, cost estimate for 3 seeds x models + learned controls
  EVIDENCE: pilot 1 000 steps seed 0: M1 0.323 s/step 3.0 GB; M2-nombre 6.30 s 9.5 GB; M2-marques 10.08 s 10.7 GB (journal 17/11); full run estimate on the Mac 2 000 steps ~30 h + ~3 h evaluation; GPU to measure
- [x] G7 page CTE updated and republished, publication validator exit 0, local commit (no push)
  EVIDENCE: page CTE v22 (7 jalon-1 rows), validator 0 FAIL 1 WARN, local commit 55a07f1 on jalon-0, nothing pushed
- [x] G8 step-7 evaluation code: threshold on fit at seen delays, frozen; dev registries; 3 seeds averaged per trace then per machine; gate on lower bounds; paired comparisons; test_structural read once; tests both ways
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -m pytest -q tests/test_jalon1_eval.py 2>&1 | tail -1
  EXPECT: 19 passed
  EVIDENCE: 19 passed (17/11); pipeline run end to end on the pilot M1 checkpoint (181 s) and combine; M2 table 0.011-0.014 s per energy; registry cache-key defect fixed (journal 17/11)
- [x] G8b GPU training path: precision float32 / bf16 autocast, device, float64 evaluation; float64 path unchanged bit for bit; tests both ways
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -m pytest -q tests/test_jalon1_precision.py 2>&1 | tail -1
  EXPECT: 5 passed
  EVIDENCE: 5 passed (17/11); float64 energies and gradients of M1, C2, both M2 identical to the old code (12/12 tensors), a float32 run differs on 12/12; affected test files 166 passed + test_model 31 passed
- [x] G9 trained runs: 3 seeds of M1, C0, C1', C2, M2-nombre, M2-marques, 2 000 steps, grid point 0, each evaluated on dev
  EVIDENCE: 18/18 trained on Modal L40S float32, 12 000 steps (not 2 000: learning curve, journal 17/11), none diverged, about 6 $; 18/18 evaluated in float64 on CPU (12 on the Mac 17/11, 6 M2 on Vast 18/11 in 15 parts each, 0.69 $), returncode 0
- [x] G10 gate read on dev (combined_dev.json), smallest passing model chosen, test_structural read once for it
  EVIDENCE: results/jalon1/combined_dev.json (18/11): no arm passes. Lower bounds (all traces > 0.2, k* 7-8 > 0.5): m2_number 0.182 / 0.228, c2 0.168 / 0.214, m2_marks 0.165 / 0.177, global 0.129 / 0.144, c1p 0.038 / 0.032, c0 0 / 0. No model chosen, so test_structural NOT read (left sealed). Answer to H3 on this setup: B
- [x] G11 report, page CTE, cursor demonstration, local commit
  EVIDENCE: 24/11: report `docs/jalon1/RAPPORT_JALON_1_2026-11-24.md` (test_structural: compare 0.986 [0.981], J 0.975 [0.966] / 0.974 [0.967], count +0.456 [0.444], ceiling 0.999; negative results M1/M2; 10 points found, 7 open); its numbers checked against the result files; cursor demonstration on page CTE section 16 (three dev traces, exact judge, M3-S seeds, rule-blind control), data script `pages_projet/cte_calculs/jalon1_curseur.py` passes and fails with k* shifted by one; option A reported (journal 24/11): held couples 0.973 vs seen 0.990 on dev, gap -0.017 [-0.022; -0.012] carried by seed 2, reference -0.002; page CTE republished; local commit, nothing pushed

## Revision R1 (2026-11-23) -- docs/jalon1/PROTOCOLE_JALON_1_R1_2026-11-23.md

- [x] R1-0 R1 committed before any dev reading of M3 (its commit is its timestamp); page CTE updated before the commit
  EVIDENCE: 23/11, go-ahead of the author 17:07 UTC ("ok pour commiter"): committed with this line (commit "jalon 1, revision R1"), nothing pushed; page CTE: 4 rows added to the progress table (19/11 review, R1, M3 code and fit, trainings to come); publication validator 0 FAIL, 1 WARN; no M3 energy computed on dev or test_structural before this commit
- [x] R1-1 measures "link" (J on swapped trigger / response, delay-only level computed on the swaps) and "count" (paired difference to the rule-blind control); seeded both ways: exact judge on the swapped rule J = 1, judge ignoring the swap J = 0, best delay-only = its computed level
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -m pytest -q tests/test_jalon1_r1.py 2>&1 | tail -1
  EXPECT: 15 passed
  EVIDENCE: 23/11: exact judge on the swapped rule J = 1, judge ignoring the swap J = 0, best delay-only = its computed level, for trigger and response; count +1 / -1 on exact against blind; mutant J with "or" caught (2 tests fail). The assembly of the three clauses on trained checkpoints is not written yet (R1-5/6)
- [x] R1-2 end-of-trace stratum added to fit (k* 5..9 from an obligation open at the end, 4 traces per cell, horizon and k*); the fit traces already drawn are unchanged; tests both ways
  EVIDENCE: 23/11: option_e_r1.json = the 55 744 rows of option_e.json identical + 11 960 fit_end rows (299 cells, none left out, 4 per cell, horizon and k*, all from_end by option_e.k_star); rebuilt by `jalon1 build-e-r1` with identical content; a draw reusing the fit registry's key changes the fit rows
- [x] R1-3 M3 (sizes S and L), its controls (rule-blind, k hidden, imposed equality), shuffled names (one permutation of events and one of propositions per example, on the trace and on every slot); tests both ways
  EVIDENCE: 23/11: M3-S 10 377 parameters, M3-L 22 929; 8 arms; khid energy independent of k, blind independent of the rule, plain depends on both; state identities not read (mutant caught), sink bit read; renaming keeps the judge's three atomic tests on 100 %, a trace-only renaming does not (mutant with the wrong permutation on the trigger caught, 3 tests fail); ceiling invariant under renaming without training
- [x] R1-4 fit test on fit only: size S fits every kind of pair, followed apart, on 2 then 32 machines; number of steps frozen in the journal before any dev reading
  EVIDENCE: 23/11, FIT only, seed 0: M3-S on 32 machines, 20 000 steps: every kind of pair (t1, t2, two delays, same delay, end of trace) at 1.000 on training pairs, on held-out pairs of the same machines and on the next 32 FIT machines; at 6 000 steps same-delay still 0.795. On 2 machines, 8 000 steps: same delay 0.962, end 0.894. Steps frozen: 20 000, plain sampling (journal 23/11)
- [x] R1-5 trainings on the Mac: M3-S, M3-L and the three controls, 3 seeds
  EVIDENCE: 23/11, 18:14-19:32, 24/24 runs exit 0 (results/jalon1/r1_train/queue.log), 20 000 steps, FIT only, float64 CPU; final FIT slice: M3-S, M3-L, ceilings 1.000 on every kind of pair; blind and k-hidden 0 on "two delays"
- [x] R1-6 the three clauses read on dev; smallest passing size chosen
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -c "import json; print(json.load(open('results/jalon1/r1_train/eval_dev/combined_r1_dev.json'))['kept'])"
  EXPECT: m3s
  EVIDENCE: 23/11, combined_r1_dev.json: M3-S compare 0.973 / 0.974 (lower bounds, all / k* 7-8), link J trigger 0.955, response 0.971 (swapped right 0.974 / 0.985 > delay-only 0.218 / 0.227), count minus blind +0.440; M3-L passes too (1.000 / 1.000, J 0.998 / 0.997, +0.433); blind and k-hidden 0. Smallest passing: M3-S. Assembly seeded both ways before the dev read (4 wrong versions caught)
- [x] R1-7 test_structural read once for the chosen model, with the author's go-ahead
  CHECK: cd ~/Documents/Projects/constrained-trace-ebm && .venv/bin/python -c "import json; c=json.load(open('results/jalon1/r1_train/eval_test/combined_r1_test_structural.json')); print(c['kept'], c['arms']['m3s']['gate']['passes'])"
  EXPECT: m3s True
  EVIDENCE: 23/11, go-ahead 19:12 UTC, read plan committed before (fd7d324), run by the author 20:46-21:02; lock m3s seeds 0-2 + controls m3s_blind, m3s_eq. M3-S on 6 760 traces / 60 machines: compare 0.981 / 0.982 (lower bounds), J trigger 0.966, response 0.967, swapped right 0.980 / 0.982 > delay-only 0.221 / 0.231, count +0.444; ceiling 0.998; blind 0. H3: A
