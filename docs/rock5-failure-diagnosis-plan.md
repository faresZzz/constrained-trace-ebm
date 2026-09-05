# Rock 5 — what must be checked before any C4/C5/C6 failure is reported as a result

*Written and committed **before the headline numbers exist**. The production run is still executing;
no `results/synthesis.csv` has been read. This file exists so that the diagnosis of a negative result
cannot be assembled after seeing which way it went.*

---

## 0. The rule this file enforces

> **"It did not clear the bar" is a result only once the instrument is proven sound. Until then it is
> a symptom, and the first suspect is us.**

A claim can fail for two very different reasons, and reporting the second as the first would be the
worst outcome this project could produce:

- **(a) The method genuinely does not do the thing**, measured on a correct instrument. That is a
  result, and `PLAN.md` pre-commits to publishing it: *"a negative result is published"*.
- **(b) We defined it wrong, wired it wrong, trained it too little, or built a registry that cannot
  show the effect.** That is a **defect**, and reporting it as (a) would put a false negative into the
  literature under a pre-registration's authority.

The asymmetry is deliberate: **(b) is the prior**. Five defects have already been caught inside this
rock alone — a CEM projection that collapsed 61-81 % of candidates, a missing `τ`, a tautological
bit-identity test, a ratio median that was not per-instance, and a dropped half of C6's conjunction.
None would have tripped a guard.

## The line between a fix and a tune, stated before it is needed

- **Fixing a divergence between the implementation and the frozen protocol is mandatory**, at any
  time, however the numbers look. That is not tuning; the frozen text is the specification and the
  code is supposed to implement it.
- **Changing the frozen protocol — a threshold, a budget, an estimand, a scope — is forbidden**
  (`PLAN.md` §Rules R1), however the numbers look.
- Anything that improves a claim's outcome and is *not* a divergence from the frozen text does not get
  applied. If it is worth doing it is worth declaring as a **separately reported, secondary** analysis
  with its own name, never folded into the headline.

---

## 1. The six candidate causes, each with the test that decides it

### H1 — The energy landscape does not rank the repair below the start

If `E(optimal repair) ≥ E(invalid start)`, no method that *minimises* `E` can find the repair. This is
a property of the landscape, and it is measurable **with no search at all**.

**Decisive test — the ceiling test.** At horizon 14 the Hamming-3 ball is exactly
`C(14,1)·5 + C(14,2)·25 + C(14,3)·125 = 47 845` candidates, so it is enumerable. The measured runs
below report **47 846**: the same ball with the start `a⁰` itself included, which the enumerator
scores first so that `E(a⁰)` sits in the same ordering as everything else. Score every one,
sort by energy, and ask:

- is `argmin_E` over the ball a **valid** trace?
- what is the rank of the first valid trace?
- is `E(a*) < E(a⁰)`?

`argmin_E` over the ball is the **best any energy-guided search could ever return** at unlimited
budget. So:

| ceiling test says | then a C4/C5 failure is |
|---|---|
| `argmin_E` is usually valid | **not the landscape's fault** — look at the search, the budget, or the registry |
| `argmin_E` is usually invalid | **the landscape's** — and C4 is measuring a real property of the learned energy, not a search defect |

### H2 — The margin-trained model is undertrained, and we already have the evidence

⚠️ **This is the strongest a-priori suspect, and it was visible before any Rock 5 number.**
`results/training_runs.json`, the three `global` checkpoints the headline uses:

| checkpoint | best dev accuracy | `best_step` |
|---|---:|---:|
| `global_g7_s0` | 0.92920 | **1500** |
| `global_g7_s1` | 0.88916 | **1500** |
| `global_g7_s2` | 0.86230 | **1500** |

**All three peak at the last evaluated step** — the arm was still improving when the budget ran out.
Every other arm has plateaued (`binary_classifier` at 750/1250/250, `event_only` at 1000/500/1000).
`PROTOCOL.md` §3.2(b) already recorded this for C1 and called §4.8's justification empirically false.
The R-d track then measured what more training buys: **C1 `0.787 → 0.920`**, T3 `0.597 → 0.713`.

**So the headline objective of C4, C5 and C6 is the one arm known to be undertrained.**

**Test.** `results/rd15k/checkpoints/` holds rungs at 1500 / 3000 / 6000 / 10000 / 15000, and
`rung1500_identity_proof.json` proves the 1500 rung is tensor-identical to the frozen checkpoints.
Re-run the ceiling test and a bounded search sample **across the rungs**. If repair quality climbs
monotonically with training, a failure at the frozen 1500-step budget is **a statement about the
budget, not about gradient search on learned energies** — and must be worded that way.

> **The headline stays at the frozen 1500-step budget.** The rung sweep is a **separately reported
> secondary analysis**, exactly as R-d was for C1. It does not become the claim.

### H3 — A sign or wiring error in the objective

Partly retired already: the sign checks are in `tests/test_arms.py` (valid strictly below invalid for
all three objectives, with measured numbers), and the missing `τ` was found and fixed. What remains
to check is that the **specification actually reaches the energy** on the Rock 5 path — the cycle-2
channel ablation established the machinery for this: permute the property channel and the energy must
move. If it does not move on the repair path, the search is optimising a spec-blind cost.

### H4 — The search is mis-implemented

Largely retired: bit-identity against the pilot-validated `optim.py` over 4 seeds (driving
`_run_general`, not the short-circuit), `feu_spent == 300` on all 18 cells and all 252 smoke rows,
`restarts = 0`, coverage measured (random 262.4 distinct, CEM 92.4). What remains is per-arm: does the
gradient arm's energy actually **decrease** over its 100 steps, and does its best soft iterate snap to
something different from its start?

### H5 — The task is genuinely hard at 300 FEU

For planning this is already quantified and committed: the `π_plan` random null is **0.001000**
(`docs/rock5-engine-readings.md` §3.2), so C6's bar of `LB ≥ 0.50` sits ~500× above the prior. That
does not excuse a failure, but it is the context a reader needs, and H1's ceiling test bounds what was
attainable.

### H6 — The registry cannot show the effect

Already characterised and stratified before any number: the paired-negative cohort has `d_opt = 1` by
theorem, where 300 random draws cover the one-edit neighbourhood densely, and C5's own pilot precedent
measured random 85/96 against gradient 84/96 on exactly such a cohort. The registry now spans
`d_opt ∈ {1,2,3}` and every C4/C5 figure is ventilated by stratum, so this cause is *visible* in the
output rather than hidden in an aggregate.

---

## 2. What each verdict is allowed to say

| if | the report says |
|---|---|
| ceiling test fails (argmin invalid) **and** rungs do not fix it | the learned margin landscape does not support repair at this scale — a genuine, publishable negative |
| ceiling test passes but the search fails | the landscape supports it and the **search at 300 FEU** does not — which is what C5 is about, and is still a result |
| rungs fix it | the failure is **the frozen training budget**, reported as such, with the headline unchanged and the sweep beside it |
| a divergence from the frozen text is found | it is a **defect**: fix it, re-run, and record what was wrong |

**No verdict is written as a bare "C_n failed."** Every one carries its distance to the threshold, its
ventilation, its null where one exists, and which of H1-H6 the evidence supports.

---

## 3. The diagnosis, run before the headline numbers — and the prediction it forces

*Added 2026-09-05 while the production run was still executing. Every number here is from the **fit**
split; no `results/synthesis.csv` row has been read. Recorded now precisely so that what follows is a
**prediction**, not an explanation assembled after seeing which way the result went.*

### 3.1 H1 is refuted: the landscape is not the problem

The ceiling test, at the frozen 1500-step budget, on 5 fit instances at horizon 14, enumerating the
**entire 47 846-candidate Hamming-3 ball**:

| | measured |
|---|---|
| `argmin(E)` over the whole ball is an oracle-**valid** trace | **4 / 5** (the fifth: first valid at **rank 1**) |
| `E(optimal repair) < E(invalid start)` | **5 / 5** |

The learned margin energy puts valid traces at or immediately beside the bottom of its own search
space. **No C4/C5 failure can be attributed to the landscape failing to rank the target.** H1 is
retired, and with it the most damaging possible reading of a negative result.

### 3.2 The gradient arm descends — it is simply out-competed, and the reason is combinatorial

Where each arm's returned candidate sits in the ball's own energy ordering (same 5 instances):

| arm | returned rank, of 47 846 | percentile |
|---|---|---|
| random | 18 – 207 | 0.04 – 0.43 % |
| gradient | 252 – 6 540 | 0.53 – 13.7 % |
| CEM | 193 – 607 | 0.40 – 1.27 % |

Gradient lands in the top few percent of a 47 846-point space — it is **descending**, not stalling.
It is beaten. And the reason is not landscape quality but **which shell of the ball each arm searches**:

| arm | d=0 | d=1 | d=2 | d=3 | mean edits | success |
|---|---:|---:|---:|---:|---:|---:|
| random | 0 | **18** | 33 | 21 | **2.042** | **56 / 72** |
| gradient | 1 | 8 | 16 | **47** | 2.514 | 30 / 72 |
| CEM | 1 | 3 | 9 | **59** | 2.750 | 18 / 72 |

*(24 fit instances × 3 search seeds, `l3_margin`.)* Success tracks the edit count exactly, and every
instance in this cohort has `d_opt = 1`.

**The mechanism, stated exactly.** §6.2's gradient projection keeps the top-`r = 3` positions **free**
at every step and resets the rest; nothing pushes the arm to spend fewer than `r` edits, so it snaps
at `d = 3` in 47 of 72 runs. CEM's projection keeps exactly `r` deviations once over budget, so it is
worse still, at 59 of 72. Random's prior draws `d ~ Uniform{1,2,3}`, spending ~100 of its 300 draws
inside the **1-edit shell — which has only `5T` members**, 70 at `T=14`:

| horizon | 1-edit shell | covered by ~100 draws | 2-edit shell | covered | 3-edit shell | covered |
|---:|---:|---:|---:|---:|---:|---:|
| 14 | 70 | **100.0 %** | 2 275 | 4.40 % | 45 500 | 0.220 % |
| 22 | 110 | **90.9 %** | 5 775 | 1.73 % | 192 500 | 0.052 % |
| 30 | 150 | **66.7 %** | 10 875 | 0.92 % | 507 500 | 0.020 % |

On a `d_opt = 1` registry, random performs an almost exhaustive sweep of the exact shell the answer
lives in. **That is arithmetic, not landscape quality** — and it is a property of the frozen protocol,
not a defect: §6.2's own pilot already measured random 85/96 against gradient 84/96 and scoped C5's
comparison accordingly.

### 3.3 The prediction this forces, recorded before the numbers

Random's coverage of the shell containing the optimum **collapses as `d_opt` rises** — 100 % → 4.40 % → 0.220 % at `T=14` — while the gradient arm's structural preference for spending all three edits stops
being a handicap and starts being aligned with the target.

> **Predicted, before seeing any `test_structural` result: C5's `Δ = gradient − best-of{random, CEM}`
> is most negative on the `d_opt = 1` stratum, closer to zero on `d_opt = 2`, and least negative —
> possibly positive — on `d_opt = 3`. A monotone ordering `Δ(d=1) < Δ(d=2) < Δ(d=3)`.**

This is falsifiable and it predicts a **sign pattern**, not a possibility — `PLAN.md`'s own lesson from
§5.6, where a rule permitting either sign reported nothing. If the ordering does not appear, the
combinatorial explanation above is wrong and the diagnosis must be reopened.

**And it is why the pooled C5 figure must never be quoted alone.** A single Δ over all three strata
would average a stratum where the comparator is near-exhaustive with one where it covers 0.2 % of the
relevant shell, and would report the mixture as a property of gradient search.

### 3.4 What is still open

H2 — the undertrained `global` arm, all three checkpoints peaking at the last evaluated step — is
**not** resolved by the above: the ceiling test says the landscape is already good enough at 1500
steps for the *optimum* to be valid, but not whether more training would make the gradient path easier
to follow. The rung sweep remains a declared secondary analysis, to be run after the headline, at the
frozen budget for the claim itself.
