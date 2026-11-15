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
