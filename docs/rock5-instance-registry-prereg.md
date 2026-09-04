# Rock 5 — pre-registration of the frozen instance registry

*Written and committed **before the registry is built** and before any repair or planning search has
run. Companion to [`rock5-registry-sizing.md`](rock5-registry-sizing.md), which fixed the row count,
the publication decision, the L2 null and four readings of [`PROTOCOL.md`](../PROTOCOL.md) §6. This
file fixes **which instances exist**, and it exists so that the answer cannot be adjusted after a
number is seen.*

[`PROTOCOL.md`](../PROTOCOL.md) §6.3 restricts the C4 headline to **budget-feasible** instances and the
C6 headline to **goal-feasible** ones, and requires the `d_opt` histogram to be published. It does not
say where repair starts come from. That gap is closed here, in writing, in a committed path.

---

## 1. The fact that forces the decision

Every one of the **7 280** held-out pairs has `Hamming(positive, negative) = 1` — measured, 7 280 of
7 280 — with the positive oracle-valid and the negative oracle-invalid. So for a repair start drawn
from a paired-corpus negative, the minimum-Hamming valid repair is at distance **exactly 1**: at most 1
because the positive twin is a valid trace one edit away, at least 1 because the start is invalid.

**`d_opt = 1` for that entire cohort, known without running a single search.**

§6.3 anticipated this and pre-committed the honest wording — *"finding one-edit repairs while
searching a radius-three ball"*. It has two consequences, both recorded before any number exists:

- C4's quality criterion `median(d_found / d_opt) ≤ 2.0` degenerates to `median(d_found) ≤ 2`.
- **C5 is weak on such a cohort by construction.** §6.2's own pilot measured random at **85/96**
  against gradient at **84/96** on exactly this kind of registry, and said why: with `|Σ| = 6` and
  horizons of 14–30, 300 draws cover a one-edit neighbourhood densely. A C5 that fails there is a
  measurement of the registry, not of the landscape.

Measuring C5 only where it cannot discriminate would produce a number that says nothing and reads
like a verdict. Measuring it only where it can would be choosing the registry to make a claim come
out. The registry is therefore **stratified**, and the stratum is **ventilated like a tier**.

> **Decision, taken 2026-09-05 before any search: the repair registry spans `d_opt ∈ {1, 2, 3}`, and
> every C4/C5 headline number is reported per `d_opt` stratum as well as per tier. No aggregate over
> `d_opt` is quoted without that ventilation.**

This is the rule [`PLAN.md`](../PLAN.md) §Rules already carries — *"no headline aggregate is quoted
without a ventilation against the mechanism it summarises"* — applied to the axis that, here,
**is** the mechanism. On this project a macro-average was wrong about the mechanism four times.

---

## 2. The repair registry, constructed deterministically

The held-out split has **455** `(spec_id, tier)` cells, each holding exactly **16** pairs. Each cell
contributes a **nested triple** of instances sharing one base trace, so that `d_opt` is the only thing
that varies within the triple and the three strata are **paired by construction**:

1. **`d = 1`** — `a⁰₁` is the `negative` of the pair in the cell with the lexicographically smallest
   `pair_hash`. Its `d_opt` is 1 by §1, and is re-measured per instance anyway rather than assumed.
2. **`d = 2`** — `a⁰₂` is a trace at Hamming 1 from `a⁰₁` whose **measured** `d_opt` is exactly 2.
3. **`d = 3`** — `a⁰₃` is a trace at Hamming 1 from `a⁰₂` whose **measured** `d_opt` is exactly 3.

Each step is legal because one event edit moves `d_opt` by at most 1, so `d_opt = 2` is reachable from
a `d_opt = 1` trace and `d_opt = 3` from a `d_opt = 2` trace — when it is reachable at all.

**Which neighbour, exactly.** The Hamming-1 neighbourhood of a trace of length `T` over `|Σ| = 6` has
`5T` members — 70 to 150 — so it is enumerated **in full**, and one `min_hamming_repair` call prices
each. Among the neighbours whose measured `d_opt` equals the target, the chosen one minimises

```
sha256(f"{spec_id}|{tier}|{d}|{position}|{symbol}").hexdigest()
```

A hash order rather than `(position, symbol)` order, deliberately: the natural order would place every
synthetic edit at the lowest free index, and edit **position** is exactly the kind of nuisance axis
that could correlate with search difficulty. The rule is deterministic, seedless, reproducible from the
`spec_id` alone, and blind to every outcome.

**When a stratum is empty.** If no Hamming-1 neighbour of `a⁰_{d−1}` attains `d_opt = d`, the cell
contributes no instance at that stratum. This is **recorded and reported**, never back-filled from a
different cell and never replaced by a nearby `d_opt`. Expected registry size: **455 × 3 = 1 365**
repair instances minus the empty strata, whose count is an R5.0 measurement.

**Feasibility.** Every instance built this way has `d_opt ∈ {1, 2, 3} ≤ B_edit = 3`, so it is
budget-feasible by construction. The infeasible table §6.3 requires is therefore expected to be
**empty for the repair task**, and that is reported as the fact it is, not omitted as a missing
section.

---

## 3. The planning registry

One instance per `(spec_id, horizon)` over the **180** held-out specs and the three horizons
`{14, 22, 30}` — **540** candidates. All 180 held-out specs carry a `Reach` goal (measured: 180/180).

**Goal-feasible** means `search.shortest_goal_plan(spec, horizon)` returns a plan; that call is the
exact product-automaton search, it supplies `len_opt`, and it consults no learned model. Infeasible
`(spec, horizon)` instances are **excluded from the C6 headline and reported in their own table**, per
§6.3. The split is an R5.0 measurement and is not guessed here.

---

## 4. Instance identifiers

Following Rock 4's scheme (`baselines.py`, `instance_id = f"{pair_hash}:pos" | f"{pair_hash}:neg"`),
so an instance id carries its own provenance back to the corpus:

| task | `instance_id` | example |
|---|---|---|
| `repair` | `f"{base_pair_hash}:r{d}"`, `d ∈ {1,2,3}` | `3f9c…a1:r2` |
| `planning` | `f"{spec_id}:h{horizon}"` | `spec_0417:h22` |

`task` is a separate key column, so the two namespaces never need to be disjoint; they are anyway.

---

## 5. Two things declared now so they cannot be chosen later

**5.1 The bootstrap stream.** `claims._stream(label)` maps a label to
`default_rng(SeedSequence([EVAL_SEED, label]))`. Labels **0, 1, 2, 3** are taken by C1, C1-int, C3 and
C2 (verified at `claims.py:448, 519, 606, 789`). **Rock 5's paired bootstrap uses label `4`.**
Registry construction uses **no** RNG at all — §2's hash order replaced it — so no second label is
claimed.

**5.2 The fallback if compute forces a subsample.** The engine's per-instance cost is not yet
measured. If the full registry cannot be run, instances are dropped by a rule fixed **here**, before
any result exists: within each `(task, tier, d_opt)` stratum — and each `(task, horizon)` stratum for
planning — keep the instances whose `sha256(instance_id)` is smallest, down to a uniform per-stratum
cap. The cap is chosen from **wall-clock timing only**, is recorded in `synthesis.run_config.json`, and
every stratum keeps the same cap so no stratum is thinned to flatter a number. `PROTOCOL.md` §3's
floor of **60 held-out FSM roots per headline stratum** is a hard constraint on any such cap: a
subsample that breaks it is not taken, and the run is shortened another way or not at all.

---

## 6. What R5.0 must report before R5.2 may start

Numbers, not adjectives — `PLAN.md` §Rules R7.

- `d_opt` histogram over the built repair registry: `d=1: ___ · d=2: ___ · d=3: ___`, plus the count of
  empty strata and the cells they came from.
- `len_opt` histogram over the goal-feasible planning registry: min / median / max.
- Goal-feasible vs infeasible counts, and the infeasible table itself.
- Roots contributing per headline stratum, each `≥ 60`.
- Duplicate keys `= 0`, missing keys `= 0`.
