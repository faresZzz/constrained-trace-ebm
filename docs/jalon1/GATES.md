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
- [ ] G11 report, page CTE, cursor demonstration, local commit
  EVIDENCE: pending
