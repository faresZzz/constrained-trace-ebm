# Milestone 0 journal

Frozen settings, sample sizes, fingerprints and dated deviations from the
milestone-0 protocol (written in French, outside this repository, validated by
the author on 2026-11-15). One dated entry per event; nothing is edited after
the fact.

## 2026-11-15 -- task 0, setup

- Local branch `jalon-0` created from `master` at `4b9ac6b`. Nothing pushed.
- The six uncommitted corpus-v3 files (`audit.py`, `census.py`,
  `generator.py` and their tests) are left untouched and are never staged on
  this branch.
- `.gitignore`: `results/jalon0/shards/` and `results/jalon0/carte/`.
- Publication validator before any change: 0 FAIL, 1 WARN (two small files
  under `data/`, pre-existing).
- `docs/jalon0/exploration_ids.txt`: the 90 exploration instance ids (30 per
  `d_opt` in {1, 2, 3}, seed 20261115), copied from the solver trial run on
  2026-11-15. They are the pilot set; confirmation excludes every
  `(spec_id, tier)` cell they touch.
- Frozen solver settings (protocol, technical decision 1): rounding beta = 6,
  positions fixed left to right.
- `docs/jalon0/PROTOCOLE_JALON_0_2026-11-15.md`: the milestone-0 protocol
  (French), committed verbatim as the preregistration before any measurement.
  It is the file copy closed on 2026-11-15 in the evening; the author approved
  committing it on 2026-11-15 at 22:24 UTC.
- Tests written so far: `tests/exact/bruteforce.py` (enumeration reference),
  `test_bruteforce.py` (10 pass: oracle = product automaton and brute P_q(Sat)
  = `soft.log_satisfaction` on the 10 368 traces of control E0; toy machine
  44/729), `test_registry.py` (T12, fails until `exact/registry.py`).

## 2026-11-15 -- tests written before the code (protocol step "Tests d'abord")

- `tests/exact/`: `test_dp.py` (T1, T2, T3, T5, T6), `test_rounding.py` (T4,
  rounding parts of T10 and T13), `test_energies.py` (T7, T8),
  `test_simultaneous.py` (T9), `test_samplers.py` (samplers part of T10),
  `test_rock5_variants.py` (T11), `test_run.py` (T13, T14), `test_registry.py`
  (T12). Each module docstring states the API the module must provide. All
  fail until their module lands; `test_bruteforce.py` passes (the yardstick).
- Small automata come from their Sat set (`dp.from_traces`, a trie), so the
  counter-examples of milestone -1 (propositions 4.5, 5.5, 8.4) are tested as
  stated.
- Gap found, not filled: the protocol sets S2 (CEM) to `budget // 30`
  iterations, at least 1, and T10 says no sampler exceeds its budget. Both hold
  only when 3T >= 30, i.e. T >= 10. Dev horizons are 14, 22 and 30 (exploration
  set), so the case never occurs in the measurement; the tests use budgets of
  at least 30 for S2 and a T = 10 hand-built instance for `run.py`.

## 2026-11-15 -- every test proved both ways (author's rule, project rule 31)

- The author asked that every test show its normal case (it passes) and its
  abnormal case (it fails), so that no test can silently let everything
  through. `tests/exact/harness.py` runs each check three ways: on the real
  module (red until written), on `reference.py` (correct brute-force
  stand-ins: must pass) and on each mutant of `mutants.py` listed for that
  check (one realistic defect each: must raise AssertionError, any other
  exception does not count). A check with no mutant is refused at collection.
- Count: 37 checks, 46 (check, mutant) pairs, 36 mutants; the 10 yardstick
  tests of `test_bruteforce.py` have the same two-way form. All 37 reference
  runs pass and all 46 mutants are rejected; the 37 real runs are red.
- `reference.py` stand-ins for samplers, rock5_variants and run satisfy the
  contract only (budget, seeds, judging); they do not implement the CEM or the
  five switches, which is the modules' job.

## 2026-11-15 -- task 3: instance sets frozen (`exact/registry.py`, T12)

- `exact/registry.py` written; T12 green on the real module (2 checks), the
  reference passes and its 4 mutants are rejected.
- Dev repair registry: 712 instances (242/239/231 at d_opt = 1, 2, 3) over 32
  machines. Exploration: the 90 ids of `exploration_ids.txt`, 84 cells.
  Confirmation: 463 instances (158/156/149), 158 cells, 32 machines, no cell
  shared with the exploration.
- SHA-256 of the sorted instance ids, newline-joined
  (`registry.fingerprint`):
  - registry      `7cc09aa0e410c1d2f57a6c51049b03672ad15fd6316fde43446e697061dc2149`
  - exploration   `c4c739e0bdb27ef065ba8374c5e458504ed09012f12cb92d2a516d8b61b75d7b`
  - confirmation  `ed84f4110d3260310a4e522f88ff1005207f9971e2ef1cd4c75fa7afd97cbee5`
