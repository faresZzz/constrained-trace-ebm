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

---

## 7. What the built registry measured — and two bounds it puts on the claims

*Appended 2026-09-05, after the registry was built and before any search ran. No learned model has
been loaded at this point; every number below comes from the frozen corpus and the two exact searches.
The construction rule in §2–§3 above is unchanged — this section reports what applying it produced.*

### 7.1 The registry

| | repair | planning |
|---|---:|---:|
| instances | **1 326** | **540** |
| build time | 45.0 s | 2.8 s |
| duplicate ids | 0 | 0 |
| infeasible (excluded from headline) | **0** | **0** |
| held-out FSM roots | 60 | 60 |

`d_opt` histogram: **`d=1: 455 · d=2: 446 · d=3: 425`**. The `455 × 3` triples lose **39** to empty
strata (9 at `d=2`, 30 at `d=3`, where no Hamming-1 neighbour attains the target); `455 × 3 − 39 =
1 326`. Nothing was back-filled.

`len_opt` histogram: **`{4: 531, 5: 9}`** — min 4, median 4, max 5. Goal-feasibility is **540/540**, so
§6.3's separate infeasible table is **empty**, and that is reported rather than omitted.

**Admissibility, measured over the registry rather than on one hand-built instance**: plans shorter
than 2 steps **0/540**; goal satisfied at the initial state **0/540**; and §6's binding inequality
`cost(goal alone) < cost(goal + constraints)` holds **540/540**, with `len_opt − cost(goal alone)`
equal to 1 on 531 instances and 2 on 9 — **never 0**.

**Root floors.** `PROTOCOL.md` §3 requires ≥ 60 held-out roots per headline stratum. By tier:
**60 / 60 / 60**. By `d_opt`: **60 / 60 / 60**. On the `tier × d_opt` cross one cell falls to **59** —
`(t3, d=3)`, because root `74496989ad8cff7b` has a single `t3` spec whose Hamming-1 neighbourhood
never attains `d_opt = 3`. The frozen floor is **not** breached: §3 places it on headline strata, and
§3's C4 estimand is the budget-feasible registry as a whole, which carries 60 roots. `d_opt` is a
ventilation axis this cycle added. **The 59 is published beside the number it qualifies**, not hidden.

### 7.2 C6's ratio criterion cannot fail on this corpus

`Reach(props, k)` is satisfied only at a state index `≤ min(k, T)` (`oracle.py:102-109`), so every
successful plan has `len_found ≤ k`. **All 180 held-out specs carry `goal.k = 6`** — measured, not
assumed — and `len_opt ∈ {4, 5}`. The maximum attainable `len_found / len_opt` over the entire
registry is therefore **exactly `1.500000`**, against C6's threshold of `median ≤ 1.5`.

> **C6 reduces to its success-rate half (`LB ≥ 0.50`). Its plan-length half is vacuous here, and the
> report must say so.** Presenting C6 as having cleared two criteria would credit it with passing a
> test that could not have failed.

This is a property of the frozen corpus, not of any method, and it is recorded before any method has
been run against it. It does not weaken the success criterion, which is untouched.

### 7.3 C4's ratio criterion bites only on the `d_opt = 1` stratum

A repair success requires `Hamming(found, start) ≤ B_edit = 3`, so `d_found ≤ 3` always:

| stratum | instances | max attainable `d_found / d_opt` | can exceed C4's `2.0`? |
|---|---:|---:|---|
| `d_opt = 1` | 455 | `3 / 1 = 3.000` | **yes** |
| `d_opt = 2` | 446 | `3 / 2 = 1.500` | no |
| `d_opt = 3` | 425 | `3 / 3 = 1.000` | no |

So the edit-quality criterion is informative on **one third** of the registry and arithmetically
satisfied on the other two. A C4 headline pooled across strata would mix a stratum where quality can
fail with two where it cannot, and would read as a two-sided test that is one-sided in fact.

> **Every C4 number is reported per `d_opt` stratum. The pooled figure, if quoted at all, travels with
> this table.**

`PLAN.md` §Rules records three occasions on which a macro-average was wrong about the mechanism, and
this cycle has now added two more before measuring anything: the `d_opt = 1` degeneracy of §1, and
this one. Ventilation is not a precaution here either — it is the measurement.

---

## 8. Amendment to §5.2's subsample rule — the rule as written breaks its own constraint

*Recorded 2026-09-05, before any search. This corrects a rule declared in §5.2 of this file. It is
written as an amendment rather than an edit so the original rule and the reason it failed both stay
visible, which is what `PLAN.md` §Rules requires of any revision.*

§5.2 declared: "keep the instances whose `sha256(instance_id)` is smallest, down to a uniform
per-stratum cap", and in the same breath declared the constraint that governs it — "`PROTOCOL.md`
§3's floor of **60 held-out FSM roots per headline stratum** is a hard constraint on any such cap".

**Tested against the built registry, the rule violates its own constraint.** A stratum holds 99-176
instances drawn from 60 roots, so a root contributes 1, 2 or 3 of them; ranking by a hash that knows
nothing about roots draws several instances from some roots and none from others. Measured, at a cap
of 60:

| stratum | instances | roots surviving a cap of 60 |
|---|---:|---:|
| `(t1, d=1)` | 176 | **42** |
| `(t1, d=2)` | 174 | **43** |
| `(t1, d=3)` | 166 | **41** |
| `(t2, d=1)` | 176 | **43** |
| `(t2, d=2)` | 169 | **42** |
| `(t2, d=3)` | 160 | **40** |
| `(t3, d=1)` | 103 | **46** |
| `(t3, d=2)` | 103 | **46** |
| `(t3, d=3)` | 99 | **43** |

Every stratum lands **40-46 roots against a floor of 60**. The rule was unusable as written, and the
constraint written beside it is what caught it.

> **Amended rule, binding.** If a subsample is taken, it keeps **exactly one instance per FSM root
> per stratum**: within each `(task, tier, d_opt)` stratum — and each `(task, horizon)` stratum for
> planning — group that stratum's instances by `fsm_hash` and keep, from each group, the instance
> whose `sha256(instance_id)` is smallest. Deterministic, seedless, outcome-blind, and it satisfies
> the root floor by construction rather than by luck.

Measured on the built registry: **60 roots in every stratum**, except the already-disclosed
`(t3, d=3)` cell at **59** (§7.1). Sizes: **539 repair + 180 planning = 719 instances**, i.e.
**45 297 rows** at 63 rows per instance — still an order of magnitude past the 5 MiB publication
ceiling, so §2 of [`rock5-registry-sizing.md`](rock5-registry-sizing.md) is unaffected.

**This is a better design, not only a cheaper one.** One instance per root per stratum makes the
root-level mean unweighted by how many specs a root happens to contribute to a tier — under the
original registry a root with three `t1` specs would have counted three times inside its own average.
The reduction `instance → spec → fsm_hash` of `PROTOCOL.md` §3 already handles that, so the change is
not a correctness fix for the estimand; it is a variance-reduction and a cost saving that happens to
also repair the broken cap rule.

**Whether the subsample is taken at all** is decided by measured wall-clock time only, recorded in
`synthesis.run_config.json`, and never by any result.
