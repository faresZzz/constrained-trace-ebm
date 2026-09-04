# Rock 5 — `synthesis.csv` sizing, the L2 null, and whether the FEU budget is executable

*Written and committed **before the first line of Rock 5 code**, and before any repair or planning
search has been run. Nothing below is a measurement of a Rock 5 outcome; the only numbers here come
from the frozen corpus, from the four registries Rocks 3 and 4 already produced, from the frozen
constants of [`PROTOCOL.md`](../PROTOCOL.md) §6, and from three arithmetic checks reported in §4.*

This file answers three questions that [`PROTOCOL.md`](../PROTOCOL.md) §6–§7 leaves to the
implementer, and answers them in a **committed path** so that the commit is the timestamp. Rock 3's
cycle-2 declaration was first written into `_private/`, which is gitignored, and carried no verifiable
ordering until it was moved; [`PLAN.md`](../PLAN.md) §Rules records that as a rule, and this file
follows it.

Companion in form to [`rock4-registry-schemas.md`](rock4-registry-schemas.md) §3b, which made the same
publication decision for the two Rock 4 per-instance registries — but **after** measuring them. This
one is made before, because the size can be derived before, and a decision that can be made early and
is made late is a decision that had the chance to be influenced by a result.

---

## 1. How many rows `results/synthesis.csv` will have

### 1.1 Rows per instance — 63, fixed by the frozen key

[`PROTOCOL.md`](../PROTOCOL.md) §7 freezes the key as
`task × instance × objective × search × checkpoint_seed × search_seed`. Three of those axes are fixed
by §6.2 and §3 and do not depend on any choice made in Rock 5:

| axis | values | count | source |
|---|---|---:|---|
| `objective` | `margin-trained L3` (energy), `L2` (`−log P`), `classifier-logit` (`−logit(valid)`) | 3 | `PLAN.md` Rock 5, `PROTOCOL.md` §6.2 |
| `search` | `gradient`, `random`, `CEM` | 3 | `PROTOCOL.md` §6.1 table |
| `search_seed` | three independent values per instance × arm | 3 | `PROTOCOL.md` §6.2, "Seed aggregation" |
| `checkpoint_seed` | `0, 1, 2` for the two **learned** objectives; **one null** for the model-free L2 arm | 3 / 1 | `PROTOCOL.md` §7, `config.MODEL_SEEDS` |

`checkpoint_seed` is the only ragged axis, so the product is not `3 × 3 × 3 × 3`:

```
rows per instance = search (3) × search_seed (3) × [ L3 checkpoints (3)
                                                   + classifier checkpoints (3)
                                                   + L2, checkpoint-free (1) ]
                  = 3 × 3 × 7
                  = 63
```

**63 rows per instance**, of which 27 are the `margin-trained L3` cells, 27 the `classifier-logit`
control cells, and 9 the `L2` control cells. Exactly **9 of the 63** — `margin-trained L3 × gradient`
across 3 checkpoints × 3 search seeds — carry C4 and C5; the other 54 are strictly controls
(`PROTOCOL.md` §3).

### 1.2 Instances — the candidate populations, counted from the frozen corpus

Measured against `data/corpus_v2/` through `dataset.load_corpus()`, held-out split only. These are
corpus facts, not results:

| | count |
|---|---:|
| held-out FSM roots (`test_structural`) | **60** |
| specs under them (3 per root, exactly) | **180** |
| pairs | **7 280** (T1 2 816 · T2 2 816 · T3 1 648) |
| distinct `(spec, tier)` cells | **455**, each holding exactly **16** pairs |
| distinct `(spec, tier, horizon)` cells | **1 262** |
| horizons per spec | **3** each, from `{14, 22, 30}` (T3 never uses 14) |
| specs carrying a `Reach` goal | **180 of 180** |
| roots contributing to each tier stratum | **60 / 60 / 60** — `PROTOCOL.md` §3's floor is met exactly, in every tier |

Every held-out root contributes to every tier, and the floor of 60 is met **at** the floor, not above
it. That is the binding constraint on any instance-selection rule: **no root may be dropped**, in any
tier, for any task.

The **repair** candidate population is the oracle-invalid `negative` of each held-out pair; the
**planning** candidate population is `(spec, horizon)`, since §6.2's planning task needs a spec, a goal
and a horizon, and no start trace.

### 1.3 The three registry designs that satisfy §3, and their row counts

The instance-selection rule itself is frozen in wave R5.0, not here. What can be settled here is that
**every rule satisfying the 60-root floor lands in the same order of magnitude**:

| design | repair instances | planning instances | total | **rows (× 63)** |
|---|---:|---:|---:|---:|
| **minimal** — 1 per spec, per task | 180 | 180 | 360 | **22 680** |
| **per-cell** — 1 per `(spec, tier, horizon)`; 1 per `(spec, horizon)` | 1 262 | 540 | 1 802 | **113 526** |
| **exhaustive** — every held-out pair; every `(spec, horizon)` | 7 280 | 540 | 7 820 | **492 660** |

### 1.4 Bytes per row, calibrated against the two registries that exist

`results/baselines.csv` measures **450.6 bytes/row** over 18 columns (59 050 617 B / 131 040 rows), of
which four `sha256` columns cost ≈ 260 B. `results/localisation.csv` measures **1 090.4 bytes/row**
over 30 columns, inflated by three per-step list columns (`event_ids`, `state_ids`, `energy_by_step`)
that `synthesis.csv` has no analogue of.

The Rock 5 schema in `_private/plans/rock5-reparation-planification-plan.md` §5 lists ≈ 35 fields,
including at least three `sha256` hashes (start/prior, snapped trace, re-derived states). Taking
`baselines.csv`'s non-hash columns as the unit and adding one hash column, the band is **400–650
bytes/row**, and the low end is optimistic.

| design | rows | **estimated size** |
|---|---:|---|
| minimal | 22 680 | **9.1 – 14.7 MB** |
| per-cell | 113 526 | **45 – 74 MB** |
| exhaustive | 492 660 | **197 – 320 MB** |

---

## 2. (a) `synthesis.csv` is gitignored — and the decision does not depend on the design

The publication validator's ceiling is **5 MiB**
(`_publication/validate_publication.py`, `DATA_FAIL_BYTES = 5 * 1024 * 1024`). The **smallest** design
that satisfies `PROTOCOL.md` §3's 60-root floor is **9.1 MB at the optimistic end of the byte band** —
already past the ceiling by a factor of 1.8, before a single optional column is added. The design
actually likely to be chosen is past it by an order of magnitude, exactly as Rock 4's per-instance
registries were.

No column trimming closes a gap of that shape. 5 MiB over 22 680 rows is **231 bytes/row** across ≈ 35
columns — 6.6 bytes per column, when two columns alone are 64-character hashes. The arithmetic
forecloses the option rather than making it unattractive.

> **`results/synthesis.csv` is gitignored. `results/synthesis.run_config.json` and
> `results/claims_rock5.json` are committed.**

This is the rule `results/checkpoints/`, `results/baselines.csv` and `results/localisation.csv`
already follow, for the same reason and with the same guarantee: the payload is **reproducible** —
`ctebm synth --seeds 0-2` regenerates it from the frozen config (`config_hash`
`641495f4424ae2b43d8e038d06c68c4f9f0713141e1c9e664ecc72484d076942`, verified unchanged), the corpus
manifest, the recorded search seeds and the hashed checkpoints — so what is committed is the
provenance, not the bytes.

**The `.gitignore` entry is added when the file first exists**, alongside the same comment block that
carries the Rock 4 rule, so a reader meets the reason next to the rule. Adding the ignore line before
the file exists would be a rule about nothing.

**What this decision does not touch.** `results/detection.csv` (4 095 rows) and
`results/intervention.csv` (90 rows) stay committed and carry C1 and C1-int. Nothing here changes them.

**One consequence, stated rather than left implicit.** With the registry out of git, the C4/C5/C6
verdicts are auditable only through `claims_rock5.json` plus a regeneration. That is the same footing
C2 already stands on. If a smaller committed artefact turns out to be wanted, the natural one is a
per-`(task, objective, search, checkpoint_seed, fsm_hash)` aggregate — 60 roots × 21 objective-seed
cells × 3 searches × 2 tasks ≈ **7 560 rows**, comfortably inside the ceiling. It is **not** built in
this cycle: `PROTOCOL.md` §7 names one registry for this rock, and adding a second is machinery the
claims do not need (`PLAN.md` §Rules, R10).

---

## 3. (b) `checkpoint_seed` for the model-free L2 arm is the literal string `none`

`PROTOCOL.md` §7 declares `checkpoint_seed` **nullable** "(the model-free L2 arm has no checkpoint)",
and the Rock 5 plan names the trap explicitly: encoding the null as `0` would make the L2 arm
indistinguishable from checkpoint 0.

**The Rock 4 precedent, measured rather than remembered.** `results/localisation.csv` carries a
model-free arm, `position_only`. Its 10 506 rows encode "no model" as an **empty
`model_hash` field** — verified: all 3 502 × 3 `position_only` rows have `model_hash == ""`, and all
3 502 × 3 `global` rows do not. But `position_only` still carries `checkpoint_seed ∈ {0, 1, 2}`, three
duplicated rows, because there `checkpoint_seed` is a **key** column and Rock 4 kept the key a full
cross product. §7 forbids that resolution here: it says the field is nullable, not duplicated.

**Why the empty string cannot simply be transplanted.** `claims._load_rows` rejects any empty **key**
field:

```python
for column in key_columns:
    if row[column] == "":
        raise ValidationError(f"{path}: row {index} missing key field {column!r}")
```
— [`claims.py:185`](../src/constrained_trace_ebm/claims.py). That guard catches truncated rows across
all four existing registries. `checkpoint_seed` is a key column of `synthesis.csv`, so encoding the L2
null as `""` would require weakening a working guard for one column, in the one registry where a
truncated row is hardest to notice.

> **`checkpoint_seed` is `none` for every `objective = L2` row, and `0`, `1` or `2` for every
> `margin-trained L3` and `classifier-logit` row. The expected-key builder asserts the biconditional:
> `checkpoint_seed == "none"` **iff** `objective == "L2"`.**

`none` is not empty, so the guard stays intact; it is not numeric, so no parse can turn it into a
seed; and it says in the CSV what §7 says in prose. The Rock 4 precedent is still followed where it
applies: `synthesis.csv`'s **non-key** provenance field `model_hash` is the **empty string** on L2
rows, exactly as `position_only`'s is.

---

## 4. (c) Is §6.1's forward-equivalent budget implementable as written?

**Yes — the arithmetic is exact and every arm reaches 300 FEU with no rounding.** Two frozen rules on
this project have turned out to be literally inexecutable (`PROTOCOL.md` §4.7's `dev` split and its
`regime` column), so the question was asked properly rather than assumed. The bookkeeping holds:

| search | §6.1 configuration | FEU |
|---|---|---:|
| gradient | 100 steps × (1 forward + 1 backward = 1 + 2) | 100 × 3 = **300** |
| random | 300 candidate evaluations × 1 | **300** |
| CEM | population 30 × 10 iterations × 1 | **300** |

But the formula only *closes* under three readings that §6 does not separate. Each is recorded here,
before any implementation, in the same spirit as §6.2's τ disambiguation of 2026-08-12: **no frozen
constant moves**, only the reading is fixed. Two are settled by arithmetic, one by measurement.

### 4.1 The gradient arm's "best-scoring candidate" is the best **soft iterate**, not a re-scored snap

§6.2 fixes iterate selection as "the best-scoring candidate under the arm's own objective, not the
last". For random and CEM a *candidate* is discrete, and its score is the evaluation already paid for.
For gradient there are two readings, and only one fits the budget:

- **Soft reading (binding).** The forward pass of step `t` already evaluates the objective at the
  iterate `z_t`. The 100 steps therefore produce 100 scores at no extra cost; the arm keeps the
  best-scoring `z_t` and snaps it **once**, at the end. Cost: exactly **300 FEU**. Note the arm scores
  `z_0 … z_99` and never `z_100`, which is what "not the last" describes.
- **Snapped reading (excluded).** Snapping and scoring each of the 100 iterates would add 100 forwards:
  **400 FEU**, breaking the parity that C5 rests on. §6.1's table says 100 steps = 300, so this reading
  is excluded by the frozen table itself, not by preference.

### 4.2 The final candidate's post-snap score and its L1 verdict are **evaluation**, not search

§6.1 already places **oracle calls** outside the FEU budget, auditing them separately alongside wall
time and population sizes. Scoring the one final snapped candidate sits on the same footing; counting
it inside would make every arm cost **301** FEU and no arm reach exactly 300. Both numbers are recorded
per row, and neither is drawn from the search budget.

### 4.3 The planning arm's `log(marginal)` initialisation contains `−inf`, and that is benign — measured

§6.2's `π_plan` initialises the gradient arm "at the log of those same marginals", and the marginals
are **exactly zero** wherever an event is undefined at every reachable state, or admits no legal
completion of the remaining horizon. `log 0 = −inf`, and an `−inf` entry under Adam is a standard way
to produce `NaN`. Measured, in float64, with the frozen constants (`lr = 0.1`, `β = (0.9, 0.999)`,
`τ = 0.5`, reading (B)):

| quantity | measured |
|---|---|
| gradient at an `−inf` coordinate | **exactly `0.0`** — no `NaN`, no `inf` |
| Adam update at a zero gradient | `−lr · 0 / (√0 + ε)` = **exactly `0.0`** |
| the coordinate after 3 steps | still `−inf`; objective moved `2.000000 → 1.430466` |

**The recipe survives.** Its consequence is stated rather than left implicit: an event with zero
`π_plan` marginal at a position stays at probability zero for all 100 steps. That is not a defect
and it is not asymmetric — random draws from `π_plan` never pick it either, and CEM's categoricals,
initialised at those same marginals and refit only on sampled elites, never resurrect it. **All three
planning arms are confined to the support of `π_plan`, identically**, which is the only property C5
requires. And the optimum is inside that support: a constraint-respecting goal-reaching plan is legal,
so its event at step `t` is defined and completable from a state reachable at `t`, hence has strictly
positive marginal at `t`. C6 is not made unreachable by its own initialisation.

### 4.4 One reading that §6.2 does **not** settle, and that arithmetic says is decisive

This is not a budget question, but it was found while checking the budget, and it belongs beside the
other readings because it has the same shape as the defect §6.2's τ disambiguation exists to record.

§6.2's CEM repair rule reads: *"Every sampled candidate is **projected into the ball** by keeping the
`r` positions whose sampled symbol is most probable under the current categoricals and reverting the
remainder to `a⁰`."* Two readings:

- **Reading L (literal).** Rank **all** `T` positions by `p[sampled symbol]`, keep the top `r`, revert
  the rest.
- **Reading P (projection).** Rank only the **deviating** positions — those where the sampled symbol
  differs from `a⁰_t` — keep the top `r`, revert the rest. This is the identity on candidates already
  inside the ball, which is what a projection is.

Simulated at the frozen constants (`|Σ| = 6`, `m = 3.0`, `r = 3`, CEM initialised at the relaxed start,
50 000 draws per horizon; a second independent run at 200 000 draws agreed to ±0.1 pp):

| horizon | reading L: mean edits surviving | reading L: candidates collapsing to `a⁰` | reading P: mean edits surviving | reading P: projection was the identity |
|---:|---:|---:|---:|---:|
| 14 | **0.430** | **61.3 %** | 2.863 | 31.0 % |
| 22 | **0.272** | **74.5 %** | 2.969 | 9.6 % |
| 30 | **0.197** | **81.2 %** | 2.993 | 2.7 % |

Under reading L, the majority of CEM's candidates are reverted to exactly the invalid start `a⁰`, and
the arm searches a radius of ≈ 0.2–0.4 rather than 3. It is the same failure family §6.2 already names
"a **decisive protocol error**" for the additive-noise prior — an arm that returns its starting point
while every diagnostic looks healthy — and it would be worse after refitting, since elites drawn from
a collapsed population sharpen the categoricals toward `a⁰`.

> **Reading P is binding.** No frozen constant moves: population 30, 6 elites, 10 iterations, smoothing
> 0.5, no covariance, `r = 3` are all unchanged. What is fixed is which set of positions the ranking
> is taken over, and the reading discarded is the one under which C5's CEM control would have measured
> an arm that never left its start and reported it as a property of the energy landscape.

The declaration is recorded here rather than by editing `PROTOCOL.md`, because §6.2 as written is
**executable** under both readings — the criterion this project has used for its seven post-tag
revisions is that a rule be *literally inexecutable*, and this one is not. A reader checking Rock 5
therefore has one more artefact to cross-reference, and this paragraph says so plainly.

---

## 5. What is deliberately **not** decided here

- **The instance-selection rule.** §1.3 prices three designs; it does not pick one. The rule is frozen
  in wave R5.0, before any search runs, and must be deterministic and outcome-blind.
- **The feasible/infeasible split.** `PROTOCOL.md` §6.3 restricts the C4 headline to budget-feasible
  instances and the C6 headline to goal-feasible ones. Those counts are R5.0 measurements, produced by
  the exact searches, and no number is guessed for them here.
- **The `d_opt` histogram** — with one exception, which is a theorem rather than a measurement and so
  can be stated in advance. Every held-out pair has `Hamming(positive, negative) = 1` (verified:
  7 280 / 7 280), the positive is oracle-valid and the negative oracle-invalid. So for any repair
  instance drawn from a paired-corpus negative, the minimum-Hamming valid repair is at distance
  **exactly 1** — at most 1 because the positive twin is a valid trace at distance 1, at least 1
  because the start is invalid. **`d_opt = 1` for that whole cohort, with no search run.**

  `PROTOCOL.md` §6.3 anticipates precisely this and pre-commits the wording: such a run is
  *"finding one-edit repairs while searching a radius-three ball"*, never "repair within radius three".
  Two consequences follow and are recorded now, before the numbers exist: C4's ratio criterion
  `median(d_found / d_opt) ≤ 2.0` becomes `median(d_found) ≤ 2`; and C5's discriminating power on such
  a cohort is weak by construction — §6.2's own pilot measured random at **85/96** against gradient at
  **84/96** on exactly this kind of registry. **A C5 that fails on a `d_opt = 1` registry is a
  measurement of the registry, and the honest report says so** rather than reading it as a verdict on
  the landscape. Whether R5.0 draws repair starts from a harder population is left open here; what is
  closed is that the choice is made **before** the searches, and the `d_opt` histogram is published
  either way.
