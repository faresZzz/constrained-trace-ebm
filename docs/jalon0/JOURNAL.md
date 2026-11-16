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

## 2026-11-15 -- task 4: exact dynamic programs (`exact/dp.py`)

- One automaton type (time-indexed total transition table, a never-accepting
  sink), two semirings: log (P_q(Sat), |Sat_T|, E_beta) and (min, count)
  (d_opt, N_opt). Position-t tables come from forward-at-t and
  backward-at-t+1, without an extra pass. `from_spec` reuses `soft.py`'s
  transition tables, so the product automaton is the one L2 already uses.
- T1, T2, T3, T5, T6 green on the real module (10 checks); reference passes,
  mutants rejected.
- Side check on the 90 exploration instances (not a test, no tuning): d_opt
  equals the registry's measured d_opt, the registry's optimal repair is
  accepted, acceptance of the start trace equals the oracle, and log P_q(Sat)
  equals `soft.log_satisfaction` to 1e-9 on a random z, for 90/90. Largest
  product automaton: 110 states; all tables of one instance in ~2 ms.

## 2026-11-15 -- task 5: rounding and hard energies (`exact/rounding.py`, `exact/energies.py`)

- Rounding: once positions < t are fixed the forward law sits on one state,
  so P(Sat | a_t = x) is the original backward value at t + 1; one backward
  pass serves all T rounds. Ties between mathematically equal scores (common
  from the uniform law of R3/R4) go to the smallest event index, with a
  relative tolerance of 1e-12 so that last-bit noise cannot break them.
- `dp.dopt_table` now returns floats with inf (not None) on an empty Sat_T,
  so that tables feed `greedy_descent` directly.
- T4, T7, T8, T10 and T13 (rounding parts) green on the real modules (12
  checks); with dp, 22 real checks green, references pass, mutants rejected.
  No arm was run on corpus instances: the R1/R2/G0 numbers belong to the
  pilot (task 7).

## 2026-11-16 -- task 6: simultaneous update, samplers, Rock 5 variants

- `exact/simultaneous.py` (U0-U2, T9), `exact/samplers.py` (S1, S2, T10),
  `exact/rock5_variants.py` (G0-G6, T11): 9 real checks green, including the
  slow T11 check (G0 equals `optim.gradient_repair` on 10 exploration traces,
  same seed); references pass, mutants rejected.
- `optim.py` and `arms.py` untouched. S2 imports arms.py's private helpers
  (repair policy, population draw, refit) and copies only the loop, with the
  iteration count as a parameter.
- Three points the protocol leaves open, settled by the most common reading
  and reversible (each is one line); to confirm with the author before the
  confirmation run:
  1. G3 anneal: geometric schedule tau_k = 1 * 0.1^(k / (steps - 1)) (the
     usual annealing schedule); the protocol says only "from 1 to 0.1".
  2. G2 check: the iterate checked at step k is the one scored at step k
     (z_0 .. z_{steps-1}, the iterates G0 already scores), snapped with
     G0's own `_snap`, judged by `oracle.check`, +1 FEU each.
  3. S2 seeding: the passed `random.Random` draws the start (as arms.py's
     `random.Random(seed)`) after one 63-bit draw that seeds the torch
     generator of the population, so one rng replays the whole run.

## 2026-11-16 -- task 7, first half: `exact/run.py` (the pilot is not run yet)

- `run_arm` runs one of the 21 arms and judges its output with
  `oracle.check` (P5); `run_pass` writes one shard per instance (atomic,
  resumable) and one CSV per arm under `results/jalon0/<pass>/`.
  `python -m constrained_trace_ebm.exact.run pilot|confirmation`.
- Pilot seeds for G0: `fil_b_order` replays fil B's draw
  (`random.Random(20261115).sample`, 30 per d_opt, in registry order); it
  returns exactly the 90 ids of `exploration_ids.txt`, so G0 gets
  `random.Random(k)` with fil B's k. The other random arms use the derived
  SHA-256 seeds, as in the confirmation.
- R3 takes its radius from `dp.dopt` (computed, not read from the registry;
  the two agree 90/90 on the exploration set, task 4).
- T13, T14 green. Whole `tests/exact` once: 130 passed (37 real checks, 37
  reference runs, 56 mutant runs) in 84 s. Shard, resume and CSV paths
  checked by hand on the T = 10 toy instance.
- Next: the pilot (all arms on the 90 exploration traces, timed), daytime
  only and announced first; it must find fil B's R1 90/90, R2 8/90 at d_opt
  and G0 27/18/6.

## 2026-11-15 23:15 UTC -- the three readings of task 6 confirmed by the author

- G3 geometric anneal from 1 to 0.1, G2 check of the scored iterate (+1 FEU),
  S2 seeding order (torch generator first, then the start): all three kept
  as written. They are now part of the frozen settings of milestone 0.

## 2026-11-15 23:20 UTC -- pilot launched (author's go, at night)

- Timing of one run of each arm on the longest exploration trace (T = 30):
  rounding arms and U arms under 0.05 s, gradient arms 0.06 to 1.3 s, S1/S2
  at m = 16 about 2.3 s. Estimate for the pilot (random arms 3 times):
  about 25 s per trace at T = 30, about 30 minutes in all.
- `python -m constrained_trace_ebm.exact.run pilot`, log in
  `results/jalon0/shards/pilot.log`.

## 2026-11-16 ~00:10 UTC -- pilot on the 90 exploration traces

- Run: 21 arms, 4 050 rows (random arms 3 times; pilot G0 once, with fil B's
  `random.Random(k)`), about 38 minutes wall, 2 364 s inside the arms.
  CSVs in `results/jalon0/pilot/` (one per arm); the global `*.csv`
  rule of .gitignore hid them; an exception for `results/jalon0/*/*.csv`
  now commits them, as the protocol asks (shards stay ignored).
- Check against fil B (valid / at d_opt, d_opt = 1, 2, 3):
  - R1: 30/30/30 valid, 30/30/30 at d_opt -- fil B 90/90 and 90/90. Found.
  - G0: 27/18/6 valid -- fil B 27/18/6. Found, trace for trace seeds.
  - R2: 90/90 valid, but 0/2/0 = 2/90 at d_opt -- fil B 8/90. NOT found.
- Cause of the R2 gap (montage difference, found before any confirmation
  run): ties. Along R2's path, 1 113 of 2 020 rounds have several events
  with exactly the same P(Sat | a_t = x); a0's own event is among the tied
  ones in 965 of them. `rounding.py` breaks ties toward the smallest event
  index (as `reference.py` does); fil B's script computed the same score as
  (q - grad) / q, whose float noise broke ties instead. Replaying fil B's
  function here gives 8/90 again (mean 5.5 changed events); ours changes
  10.8 events on average. Neither rule is in the protocol.
- Measured on the exploration set only, with ties broken toward a0's event
  (else the smallest index): R1 90/90 at d_opt (unchanged), R2 18/90 at
  d_opt (4.1 changes on average), R4 76/90 at d_opt (was 43/90). Open
  question to the author before the confirmation; nothing changed in code.
- Time estimate for the confirmation (463 traces, every arm 3 times except
  the 8 deterministic ones): about 27 s per trace, about 3.5 h in one
  process; S1/S2 at m = 16 take 54 % of it. Under the protocol's 8 h limit.

## 2026-11-16 ~00:15 UTC -- tie rule chosen by the author; confirmation launched

- The author chose (00:05 UTC): in the rounding arms, ties keep a0's event
  when it is among them, else the smallest index. `rounding.py` and
  `reference.py` changed accordingly; new check `T4_ties_keep_a0` (Sat =
  traces ending in 0, a0 = 211: R2 and R4 must return 210), proved both ways
  with the mutant `ties_smallest_index` (the former rule).
- Pilot R arms rerun with the rule (shards and CSVs rewritten, other arms
  untouched): R1 90/90 and 90/90 at d_opt, R1* 90/90 and 90/90, R2 90/90
  and 18/90, R3 90/90 and 90/90, R4 90/90 and 76/90. fil B's 8/90 for R2 is
  not expected any more: it came from float noise breaking the same ties
  (see the pilot entry). The other pilot checks (R1, G0) stand.
- Settings frozen for the confirmation: G2, G3, S2 readings (15/11 23:15)
  and this tie rule. Confirmation launched at night with the author's go:
  `python -m constrained_trace_ebm.exact.run confirmation`, 463 traces,
  estimate about 3.5 h, log in `results/jalon0/shards/confirmation.log`.

## 2026-11-16 ~12:50 CET -- confirmation pass done (463 traces)

- Run: 21 arms on the 463 confirmation traces, 21 761 rows (deterministic
  arms once, random arms 3 times). Interrupted once at 164/463 (the
  launching session closed, 01:08 UTC); resumed detached (nohup +
  caffeinate) from the shards at 08:45 UTC, no shard lost or redone. About
  40 s per trace on a shared machine (pilot estimate 27 s).
- Gate A0: R1 valid on 463/463 by the exact judge (100 %). Passed.
- Raw rates per arm and d_opt are in `results/jalon0/confirmation/*.csv`.
  No head figure is quoted from them: the protocol's numbers (A0-A3, the
  F4 cause with its machine bootstrap) come from `analysis.py` (task 9).

## 2026-11-16 ~14:30 CET -- energies pass (A3) run after the confirmation; analysis.py

- Gap found: the confirmation pass ran the 21 repair arms but not the three
  energies of A3 (E_conf, d_opt, E_beta), which the protocol puts second in
  the confirmation order; `run.py` never called `energies.py`. The greedy
  descents are deterministic and depend on no frozen setting, so they were
  run now on the same 463 traces (and the 90 pilot traces), with nothing else
  changed: `python -m constrained_trace_ebm.exact.run energies` writes
  `instances.csv` (machine, cell, d_opt, N_opt, log|Sat|) and `energies.csv`
  (one greedy descent per energy: E_conf, d_opt, E_beta at beta = 0.5, 1, 2,
  6 and beta_i = log|Sat_i| + 1). New checks T15 (energy pass, instance
  facts), proved both ways with 4 mutants.
- Gate A0, the part that was missing: the descent on d_opt reaches a valid
  trace in exactly d_opt steps on 463/463 traces (theorem 5.3), no valley.
  With R1 valid 463/463, R3 and R1* at d_opt 463/463 and no first dead end in
  any R arm, gate A0 is passed entirely.
- `analysis.py` written (task 9), tested on the pilot first: it gives back
  fil B's figures (R1 90/90, R2 18/90 at d_opt with the tie rule, G0 27/18/6).
  Checks T16, proved both ways with 11 mutants.
- Defect found and fixed before any head figure was read: a percentile bound
  of 3.5e-17 (float noise of a difference that is exactly 0 on that draw)
  made the reading "confirmed" for G4 under the per-spec bootstrap. The
  reading now treats a bound within 1e-12 of 0 as not excluding 0 (check
  T16_reading, mutant `reading_no_tolerance`).
- A1 guard, applied as written: at d_opt = 2 the "single optimal repair"
  group has 19 traces, at d_opt = 3 it has 9 (both under 20), so no d_opt is
  kept and the head figure is the logistic slope of failure on log N_opt with
  a d_opt fixed effect, on the d_opt = 2 and 3 traces. Fractional outcome
  (mean of the 3 repetitions), weighted IRLS refitted on every draw; draws
  where the fit does not converge are counted and reported. The same estimator
  is used for "mixing on G6" in the cause of F4.
- Readings fixed here, not in the protocol, stated so the author can reverse
  them: (1) a share whose interval lies below 0 would read "the correction
  hurts", not "a cause" (it did not happen); (2) the best sampler is chosen
  on each bootstrap draw (favours the rival); (3) U0 against U2 is read on all
  463 traces, per d_opt beside.
- Running: diagnosis of the U0 traces that are not a success (protocol, cause
  searched trace by trace: symmetric start, time too short, degenerate saddle
  at the boundary): U0 again with 5 000 iterations instead of 200, and the
  number of tied positions after the first step. Detached (nohup), ~25 min.

## 2026-11-16 ~16:30 CET -- U diagnosis, independent review, report

- U0 diagnosis (`run u_causes`, 1 000 iterations instead of 200, on the 298
  U0 traces that were not a success; `u_causes.csv`): 35 reach success
  between 200 and 1 000 iterations, 254 still rise (median 1 - P divided by
  13 from 200 to 1 000 iterations, roughly t^-1.6: time too short, at an
  algebraic rate); the 2 saddles (one cell, d_opt 1 and 2) stop at P = 0.5
  after 5 iterations with the mass split between two optimal repairs at
  positions 7 and 8 -- the symmetric start of prop. 8.4; U2 succeeds on both.
  7 traces left as candidates for C8-bord, without conclusion (5 barely
  improving, 2 stopping by flatness at 1 - P ~ 1e-8), passed to the theory
  thread. The "tied positions at step 1" indicator missed both saddles (the
  symmetry is across positions): not to be used.
- A first 5 000-iteration run was stopped at 15/298 (about 45 s a trace on a
  loaded machine) and replaced by the 1 000-iteration run; nothing kept from it.
- Independent review of the report (Codex gpt-6-astra, read-only, without
  my verdict): recomputed every figure from the CSVs and found the JSON;
  3 errors and 6 over-readings, all corrected in the report.
- Report: `docs/jalon0/RAPPORT_JALON_0_2026-11-16.md`. Gate of milestone 0
  passed (A0 100 %, cause of F4 written); open: the author's review of the
  energy map (task 8).
- Full suite (task 10), once, detached, machine shared: 1 107 passed, 1
  failed and 6 errors, all in `tests/test_build.py` (registry pool exhausted:
  certified=67, c1int_eligible=4). The same file on a clean copy of HEAD
  (git archive, without the 6 uncommitted corpus-v3 files): 9/9 passed in
  20 min. The 7 reds come from the uncommitted corpus-v3 changes to
  generator.py / audit.py / census.py, not from milestone 0; left to the
  corpus-v3 question of milestone 1. Validator: 0 FAIL.
