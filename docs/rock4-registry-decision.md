# Rock 4 — where the `local_window` arm's detection rows go

*Written before any Rock 4 code is changed. It lives in a committed path on purpose: its commit is its
timestamp. A declaration git never sees is worth nothing.*

> **Provenance note, 2026-08-20.** "Written before any Rock 4 code is changed" is not established
> by this repository's history: this file was committed on 2026-08-20 (`c01d822`), 18 seconds
> before the Rock 4 implementation commit (`6703dc8`) and 72 seconds before the results
> (`44095e0`) — and the Rock 4 regeneration's own provenance (`results/detection.run_config.json`,
> `baselines.run_config.json`, `localisation.run_config.json`) records `git_commit 1a86add`,
> dated 2026-08-14. The commit message of `c01d822` records this debt in plain terms: the commit
> is late relative to the numbers it governs, and on this repository a declaration's commit *is*
> its timestamp. Line references (`PROTOCOL.md:784`, `:1224`, and the `src/` line numbers) are
> exact at `c01d822`; the `PROTOCOL.md` ones were already shifted +39 lines at birth by `40bf096`.

---

## 0. The question

Rock 4 introduces a third trained energy arm, `local_window` (`PROTOCOL.md` §4.3). `results/detection.csv`
today holds two arms and **carries the published C1 verdict**. Two readings were open:

- **regenerate** `detection.csv` so it carries all three arms; or
- leave it frozen and write the new arm's detection rows to a separate file.

This must be answered before code, for one reason that is not stylistic: the completeness guard that
decides the matter is **halting**, and it runs on a file whose current contents back a published result.

## 1. Decision

> **`local_window` is added to `evaluation.DECLARED_ARMS`, and `results/detection.csv` is regenerated
> with three arms: 2 730 → 4 095 rows (455 `(spec_id, tier)` cells × 3 arms × 3 seeds).**
> **No separate detection file.**
>
> **The Rock 4 `binary_classifier` arm is NOT added to `DECLARED_ARMS` and never appears in
> `detection.csv`.** It belongs to `results/baselines.csv` only.

Current contents, measured: 2 730 data rows, `global` 1 365 / `event_only` 1 365.

## 2. Why regenerate

`PROTOCOL.md` §7 ([PROTOCOL.md:1224](../PROTOCOL.md#L1224)), quoted:

> **Detection** (`results/detection.csv`): one row per `spec × tier × split × regime × arm ×
> checkpoint_seed`. **`arm` is part of the key** — without it the full model and the event-only control
> overwrite each other while a schema check still passes. Every declared arm must be present in every
> evaluation cell.

`PROTOCOL.md` §4.6 ([PROTOCOL.md:784](../PROTOCOL.md#L784)) enumerates the arms by name:

> A **minimal factorial grid, 8 configurations, identical for every arm** — global, event-only and
> local-window

**The reading, stated as a reading and not as a quote:** §4.6 names `local-window` as one of the three
arms; §7 requires every declared arm in every detection cell; therefore once the arm is trained and
scored, a `detection.csv` without it is an incomplete registry. That is precisely the failure mode the
sentence in §7 exists to prevent.

Two further reasons, both verified in code rather than assumed:

1. **Provenance would misdescribe the run.** `detection.run_config.json` records `declared_arms` from
   `DECLARED_ARMS` ([evaluation.py:734](../src/constrained_trace_ebm/evaluation.py#L734)); it reads
   `["global", "event_only"]` today. Training a third arm while the provenance still declares two makes
   the provenance file state something false about its own run.
2. **The guard is halting and runs before the write.** `_assert_expected_vs_observed`
   ([evaluation.py:724](../src/constrained_trace_ebm/evaluation.py#L724)) raises on any missing, extra or
   duplicate key **before** `_write_csv` ([evaluation.py:730](../src/constrained_trace_ebm/evaluation.py#L730)).
   The expected set comes from `_expected_detection_keys(corpus, arms=DECLARED_ARMS)`
   ([evaluation.py:435](../src/constrained_trace_ebm/evaluation.py#L435)) and is built from the corpus alone,
   before scoring. A partial regeneration therefore cannot half-write the file: it fails and leaves the
   existing CSV untouched.

## 3. Why the classifier stays out

1. **PROTOCOL never declares it as a detection arm.** §4.6's enumeration is `global, event-only,
   local-window`. The only other mention is `classifier-logit` in §3
   ([PROTOCOL.md:426](../PROTOCOL.md#L426)), and there it is a **Rock 5 synthesis control**, explicitly
   never the evidence for a claim.
2. **It cannot fill the schema honestly.** `DETECTION_COLUMNS`
   ([evaluation.py:65](../src/constrained_trace_ebm/evaluation.py#L65)) requires `mean_energy_pos` and
   `mean_energy_neg`. A scalar-validity BCE head emits a logit, not an energy. The only ways to fill
   those two columns would be a fabricated value or a NaN — and NaN is rejected by `_assert_no_nan_inf`
   ([evaluation.py:725](../src/constrained_trace_ebm/evaluation.py#L725)).

The classifier's scores go to `results/baselines.csv`, whose key `instance × arm × checkpoint_seed`
(`PROTOCOL.md` §7) is per-instance and carries `score_valid` for both energy arms and the classifier.

## 4. The order of work, imposed by the code and not by preference

`_load_checkpoints` raises if a declared arm has no entry in `results/training_runs.json`
([evaluation.py:126](../src/constrained_trace_ebm/evaluation.py#L126)) and asserts exactly
`len(DECLARED_ARMS) × len(MODEL_SEEDS)` checkpoints
([evaluation.py:162](../src/constrained_trace_ebm/evaluation.py#L162)). `training_runs.json` currently
holds `['event_only', 'global']`.

**Therefore, in this order, and no other:**

1. extend the hard-coded loop `for arm in ("global", "event_only")`
   ([train.py:486](../src/constrained_trace_ebm/train.py#L486));
2. train the three `local_window` checkpoints;
3. **only then** extend `DECLARED_ARMS` ([evaluation.py:61](../src/constrained_trace_ebm/evaluation.py#L61));
4. regenerate, under §5 below.

Extending `DECLARED_ARMS` first makes every `ctebm eval` fail immediately, on a message about a missing
arm, with nothing wrong.

## 5. The regeneration procedure, and its stop condition

`run_evaluation` resolves **both** its read of `training_runs.json`
([evaluation.py:842](../src/constrained_trace_ebm/evaluation.py#L842)) and its writes
([evaluation.py:854](../src/constrained_trace_ebm/evaluation.py#L854)) under `--results-dir`. The
regeneration therefore runs into a scratch directory first, and `results/detection.csv` is never opened
for writing until the diff has passed. No backup-and-restore dance is needed.

```bash
mkdir -p /tmp/ctebm-r4 && cp results/training_runs.json /tmp/ctebm-r4/ && ctebm eval --results-dir /tmp/ctebm-r4
```

Then diff the 2 730 rows whose `arm ∈ {global, event_only}` against the published file, on every numeric
column.

**Acceptance threshold: exactly `0.0`. Not "small".** This is not an aspiration — it is the measured
behaviour of this scoring path. The R-c identity control recorded
`{"bit_identical": true, "cells_compared": 1365, "max_abs_difference": 0.0}` in
`results/channel_ablation.json`, and `MODEL_DTYPE = "float64"`
([config.py:141](../src/constrained_trace_ebm/config.py#L141)) is why: under float32 an example's energy
depended on its batch neighbours.

> ⛔ **Stop condition.** Any non-zero difference **stops Rock 4**. It means the published C1 verdict is
> no longer reproducible. That is a defect to be diagnosed, never a tolerance to be widened.

**Control after promotion.** `ctebm eval --claims-only`
([cli.py:206](../src/constrained_trace_ebm/cli.py#L206)) must still return, unchanged:

| quantity | value that must not move |
|---|---|
| C1 lower bound | `0.7722072120949074` |
| C1 point gain `global − event_only` | `0.24795645254629628` |
| C1-int flip point estimate | `0.03333333333333333` |
| C1-int flip lower bound | `0.0` |

**Why they are expected to hold — verified in code, not assumed.** `claims.py` never reads
`evaluation.DECLARED_ARMS`. It carries its own `_ARMS = ("global", "event_only")`
([claims.py:105](../src/constrained_trace_ebm/claims.py#L105)) and drops every other row at
[claims.py:275](../src/constrained_trace_ebm/claims.py#L275) (`if row["arm"] != arm: continue`) before any
reduction. C1-int never reads `detection.csv` at all. Added `local_window` rows are therefore inert for
both verdicts. The control is run regardless: a mechanism believed inert is still measured.

## 6. What this document does not decide

- Whether `claims.py._ARMS` gains `local_window` for the C3 reduction. C3 is a Rock 4 claim with its own
  specification; this document fixes only **where the rows live**.
- The `baselines.csv` and `localisation.csv` schemas.
- `config.py` is untouched. Any new Rock 4 constant goes at **module level**, never into `FrozenConfig`;
  `config_hash` must remain `641495f4424ae2b43d8e038d06c68c4f9f0713141e1c9e664ecc72484d076942`, verified
  unchanged when this was written.

## 7. One prediction, recorded before the local arm is trained

C1's published per-tier ventilation gives the `global` arm a T3 FSM-macro AUROC of
`0.5971571180555556`. C3's success condition is a one-sided lower bound on
`ΔAUROC (global − local_window)` of `≥ 0.10` on T3 (`PROTOCOL.md` §3). For that bound to clear,
`local_window` would have to score **below `0.497` on T3 — below chance.**

**Prediction, recorded here before any local-window checkpoint exists: C3 will not clear its threshold.**
The informative quantity will be the sign and size of `ΔAUROC`, not the verdict. This is written down now
so it cannot be discovered afterwards. It changes no threshold: §3's bound and §4.5's four tolerances
stay exactly as frozen.
