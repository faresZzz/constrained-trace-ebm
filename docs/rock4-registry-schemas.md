# Rock 4 — frozen schemas for `baselines.csv` and `localisation.csv`

*Written and committed before either file exists. A schema declared after the data it describes is not
a frozen schema. Companion to [`rock4-registry-decision.md`](rock4-registry-decision.md), which fixes
where the `local_window` arm's **detection** rows go and explicitly defers these two schemas to here.*

> **Provenance note, 2026-08-20.** "Written and committed before either file exists" is not
> established by this repository's history: this file was committed on 2026-08-20 (`c01d822`),
> and the two registries' provenance (`baselines.run_config.json`, `localisation.run_config.json`)
> records `git_commit 1a86add`, dated 2026-08-14. §3b's "Recorded 2026-08-18" likewise predates
> the commit that actually landed the registries (`44095e0`, 2026-08-20). Two figures below
> describe the pre-regeneration state: in "4,095 rows / 830 KB" the row count is exact, but
> 830 KB is the old two-arm file's size (848,255 bytes) — the regenerated three-arm
> `detection.csv` is 1,276,256 bytes. The commit message of `c01d822` records the timestamp debt
> in plain terms.

---

## 0. Arm names — one artefact, one name, everywhere

The internal Rock 4 plan named the baseline arms `global_energy`, `local_window_energy` and
`binary_classifier`, while `evaluation.DECLARED_ARMS`
([evaluation.py:61](../src/constrained_trace_ebm/evaluation.py#L61)) names the trained arms `global` and
`event_only`. That is two names for one checkpoint.

> **Decision: the arm vocabulary is `global`, `event_only`, `local_window`, `binary_classifier`,
> `position_only` — one name per artefact, identical in every registry.** The `_energy` suffixes are
> dropped.

The suffix was meant to signal that the classifier's score is a logit rather than an energy. That
distinction belongs to the `score_kind` column below, not to the arm's identity: giving the same trained
checkpoint a different name in a different file is precisely the silent divergence this repository's
anti-join guards exist to catch.

Which arms appear where is not uniform, and that is intended:

| registry | arms | why |
|---|---|---|
| `detection.csv` | `global`, `event_only`, `local_window` | the three arms sharing §4.6's grid |
| `baselines.csv` | `global`, `local_window`, `binary_classifier` | C3's comparison plus the classifier control |
| `localisation.csv` | `global`, `position_only` | C2's readout and the baseline it must beat |

`event_only` is absent from `baselines.csv` because C3 compares global against local-window, and
`binary_classifier` is absent from `detection.csv` for the schema reason given in
[`rock4-registry-decision.md`](rock4-registry-decision.md) §3.

## 1. `results/localisation.csv`

**Key, frozen: one row per `instance_id × arm × checkpoint_seed`** (`PROTOCOL.md` §7).

`position_only` is deterministic and has no checkpoint, but it is materialised for each of seeds
`0, 1, 2` so the key stays total. Its three rows must be identical to each other; a difference is a
defect, not noise.

**Columns, in order:**

```
instance_id, arm, checkpoint_seed, fsm_hash, near_cluster_id, spec_id, tier, horizon, split, regime,
single_violation_slot_count, violation_index, predicted_witness, exact_step, within_pm1,
property_order_variant_id, event_ids, state_ids, proposition_signals, step_mask, energy_by_step,
model_hash, baseline_table_hash, dataset_manifest_hash, run_config_hash
```

- `violation_index` is the **ground truth, and it is `Verdict.violation_index`** — never
  `Record.corrupted_index`, which stores the T3 *trigger* (`PROTOCOL.md` §4.4). A row whose ground truth
  came from `corrupted_index` is a rejected row, not a suspicious one.
- `event_ids`, `state_ids`, `proposition_signals`, `step_mask`, `energy_by_step` are compact JSON of
  length equal to the declared horizon, stored **inline in the CSV row**. They make Rock 6's timing
  diagrams regenerable from `results/` alone — no checkpoint, no corpus, no rescoring. For
  `position_only` they are empty.
- `model_hash` is null for `position_only`; `baseline_table_hash` identifies the `(tier, horizon)` modal
  table fitted on **train only**, and must be identical across the three materialised seeds.
- The order diagnostic adds **no row**. One deterministic non-identity permutation per `instance_id` is
  recorded in the same row with its before/after values and its `property_order_variant_id`.

**The registry refuses**, with a non-zero exit: T1 rows, multi-slot instances, a witness predicted on a
masked step, ground truth taken from `corrupted_index`, a missing seed, a non-finite field, a duplicate
key, a declared cell absent, a train/test leak, or an inconsistent hash.

## 2. `results/baselines.csv`

**Key, frozen: one row per `instance_id × arm × checkpoint_seed`.**

**Columns, in order:**

```
instance_id, arm, checkpoint_seed, fsm_hash, near_cluster_id, spec_id, tier, horizon, split, regime,
label_valid, score_kind, score_valid, model_hash, parameter_count, config_hash,
dataset_manifest_hash, run_config_hash
```

**`config_hash`, not `grid_hash`.** The Rock 4 plan called this column `grid_hash`, and the wave-4.0
checklist makes a `grid_hash` the criterion for closing decision D4-01. **No `grid_hash` exists anywhere
in the code** — `grep -rn "grid_hash" src/ tests/` returns nothing — and none is added here.
`FrozenConfig.config_hash()` ([config.py:234](../src/constrained_trace_ebm/config.py#L234)) already hashes
the entire frozen config: architecture, the 8-point grid, the seeds, the budget, the split rule. It is
**strictly stronger** than a hash of the grid alone, and it already exists and is already stamped into
every checkpoint. A second hash covering a subset of the first could only ever agree with it or reveal a
bug in itself.

So the equality C3 needs — global and local-window tuned on the same grid under the same budget — is
carried by `config_hash` being identical across the two arms' rows, and D4-01 is closed on that basis
rather than on an identifier that was never built.

**Score direction is single and fixed**, so that higher always means *more valid*:

| `score_kind` | arms | `score_valid` |
|---|---|---|
| `energy` | `global`, `local_window` | `-energy` |
| `logit` | `binary_classifier` | `logit(valid)` |

`score_kind` exists so the direction convention is readable from the row rather than inferred from the
arm name — the thing §0 refused to encode in the name.

**AUROC is never computed on a single instance.** It is computed within each spec over its matched
positive/negative instances; a single-label spec fails the computation rather than being skipped.
Spec AUROCs are averaged within each `fsm_hash`, then macro-averaged over roots, then bootstrapped over
FSM roots — `B = 10000`, `α = 0.05`, paired, the same sampled indices on both sides (`PROTOCOL.md` §3).

**Pairing is validated before ΔAUROC is computed, not after.** The `global` and `local_window` arms must
present the same `instance_id`s, horizons, specs, regimes and seeds. A difference in capacity, grid,
aggregation, spec access, loss or data fails the comparison up front.

## 3. What both registries carry, and why it is not redundant

Each file is accompanied by a `run_config.json` recording git commit, full config, frozen
dataset-manifest hash and checkpoint hashes (`PROTOCOL.md` §7). The per-row `dataset_manifest_hash` and
`run_config_hash` duplicate part of that on purpose: a row separated from its provenance file — pasted
into a figure script, or joined against another registry — still carries enough identity to be traced
back or rejected.

## 3b. Where these files live, and why they are not in git

*Recorded 2026-08-18, after the files existed and their size was measured. This corrects an
expectation in §3 above, not a decision about what the registries contain.*

`.gitignore`'s `!results/*.csv` negation carries the comment "the result registries themselves must be
published", written before any per-instance registry existed. Measured, they are **`baselines.csv`
59 MB** and **`localisation.csv` 21 MB** — 131 040 and 21 012 rows, because §7 keys them per
`instance × arm × checkpoint_seed`, **32× `detection.csv`'s row count**. The publication validator's
ceiling is **5 MB**. No column trimming closes a gap of that order: the three file-uniform hash columns
(`config_hash`, `dataset_manifest_hash`, `run_config_hash`) cost **44.4 %** of `baselines.csv`, and
removing them entirely would still leave ~33 MB.

> **The per-instance registries are gitignored. Their `run_config.json` files and `claims_c2.json` are
> committed.**

This is the rule `results/checkpoints/` already follows, for the same reason and with the same
guarantee: the payload is **reproducible** — `ctebm eval --baselines` regenerates it from the frozen
config, the corpus manifest, the recorded seeds and the hashed checkpoints — so what is committed is
the provenance, not the bytes.

**The aggregate registries stay committed, and must.** `results/detection.csv` is 4 095 rows / 830 KB
and carries C1's verdict; `results/intervention.csv` carries C1-int's. Nothing about this changes them.

**What §3's per-row `dataset_manifest_hash`/`run_config_hash` were for still holds** — a row separated
from its provenance file can still be traced or rejected. That argument was made before the cost was
known; now it is measured at 44.4 % of the file. With the file out of git the trade is affordable and
is left as it is, but it is recorded here rather than left as an unexamined "on purpose".

## 4. What is deliberately not in these schemas

- **No aggregate columns.** No AUROC, no accuracy, no bootstrap bound is stored in either file. Both
  registries are per-instance, and every headline number is recomputed from them. That is what makes
  "the registry contains enough to reproduce the number" checkable rather than asserted.
- **No `verdict` column.** Verdicts live in the claims JSON, computed from these rows.
- **No side artefacts.** Anything a figure needs is in the row (§1), or it is not published.
