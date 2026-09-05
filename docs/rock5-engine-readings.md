# Rock 5 — the engine's readings, and what the fit-split pilot measured before the headline run

*Written and committed **before any `test_structural` search has been run**. Every number below comes
from the **fit** split, which `PROTOCOL.md` R9 permits and which `PLAN.md` places a pilot on precisely
so that a defect is found before a claim depends on it. `PROTOCOL.md` §6.2's own τ pilot did exactly
this and caught an arm that spent 300 FEU without moving.*

Third of three Rock 5 declarations, after [`rock5-registry-sizing.md`](rock5-registry-sizing.md) and
[`rock5-instance-registry-prereg.md`](rock5-instance-registry-prereg.md).

---

## 1. Three readings the existing code had already settled

`optim.py` implements §6.2 for `task = repair` under the L2 objective, and the R3.0b pilot validated
it — `results/pilot_l2.json` is its output, cited in §6.2. Reading it *after* the sizing declaration
was written turned three of that declaration's arguments into corroborations rather than assertions:

| declared in `rock5-registry-sizing.md` §4 | what `optim.py` already does |
|---|---|
| §4.1 the gradient arm selects the best **soft** iterate | *"returns the best-scoring iterate seen across all steps, not the last"* |
| §4.2 the finiteness probe / final scoring is evaluation, not search | the probe is *"deliberately **not** charged to either count"* |
| (undecided in §4) how L2 scores a **discrete** candidate | `_hard_objective`: the **vertex**, `0.0` if oracle-valid and `+inf` if not |

The third settles a question the sizing declaration left open. Nothing had to be invented: the
consequence is that under L2 the random and CEM arms have a **binary** objective. That is what the
exact control *is*, and §6.2's pilot measured it at 85/96.

## 2. One reading the first draft got wrong: `τ` applies to the model objectives too

The first implementation of `arms.py` applied `TAU = 0.5` to `l2_exact` and **not** to `l3_margin` or
`classifier_logit`, arguing that an objective consuming a probability rather than raw logits has "no
analogous place to insert `tau`".

It has one, and it is the only one. `PROTOCOL.md` §5 is titled **"Relaxation protocol"** and opens
with **"Temperature-scaled softmax over event logits"** — the tempered softmax *is* the distribution
the energy is evaluated on. Two things would have been wrong and invisible:

- the two model arms would have searched at `τ = 1.0` while `l2_exact` searched at `0.5`;
- more seriously, **§5's interior-consistency acceptance — Spearman ≥ 0.95 between soft and hard
  energy rankings — was demonstrated at `τ = 0.5`**. Running the search at `τ = 1.0` would have put
  the headline C4/C6 cell outside the only regime in which this project has shown its soft path
  tracks its hard one.

Fixed to `relaxation.tempered(z, TAU)`, §5's own function called by name. `hard_cost` is unaffected:
a discrete candidate is scored at its one-hot vertex, which §5's vertex-equality clause covers and
Rock 3 measured exact to `0.0`.

⚠️ **All 97 tests of the first draft passed under both readings.** A test now pins the temperature, and
it was **mutation-tested**: re-injecting the bug makes it fail (`soft_cost` `+0.88691659` against the
`τ` reading's `+0.88058191`). A test that cannot fail is not a check.

---

## 3. The fit-split pilot: 216 runs, 18 cells, no `test_structural` instance touched

16 repair instances and 8 planning instances, all from the **fit** split (asserted at run time), every
one of the 18 `(task, objective, search)` cells, one search seed. 115 s.

**Every cell spent exactly 300 FEU. Zero deviations.** The budget of §6.1 is met identically across
tasks, objectives and searches.

### 3.1 What is *not* a degeneracy

An automatic detector flagged three cells as "flat objective — every run scored identically". Two
were the detector's error, and saying so is the point of running it:

- `repair × l2_exact × random` scored identically because **all 16 runs succeeded** (`0.0` each).
  That is a perfect arm, not a flat one.
- `planning × l2_exact × {cem, gradient}` scored identically because **none of the 8 succeeded**
  (`+inf` each).

L2's objective is binary on discrete candidates by construction (§1), so "distinct scores" is the
wrong probe for it. The two learned objectives discriminate fully: 16 distinct scores out of 16 runs
in every repair cell.

### 3.2 Planning succeeded 0 times out of 8, in all nine cells — and that is the null, not a bug

§6.2 says `π_plan`'s random null is "directly interpretable: *how often does a uniformly random legal
unrolling from the entry state reach the goal without violating a constraint?*" So it was measured
rather than assumed — 8 fit specs × 3 000 draws at horizon 22:

| | measured |
|---|---|
| goal reached within `k` | 0.0990 – 0.3833 |
| **all safety constraints satisfied over the whole horizon** | **0.0000 – 0.4930** |
| **both — the null** | **0.001000** (24 / 24 000) |

At 300 draws the probability of at least one hit is **0.2593** per instance. The pilot's random arm
is exactly 300 draws, so across 8 instances it should succeed on **2.07** of them in expectation, and
observing **0** has probability `(1 − 0.2593)⁸ = 0.0906` — ordinary noise, not a signal.

**The binding difficulty is staying safe for the whole horizon, not reaching the goal.** Reaching the
goal happens 10–38 % of the time; surviving 22 steps without violating a constraint is what collapses
the product, and it varies enormously by specification — one fit spec measured **0.0000** over 3 000
draws.

**What this means for C6, recorded before the numbers exist.** C6's bar is `LB ≥ 0.50` against a
random null of **0.001**: clearing it requires roughly a **500×** improvement over the prior. The bar
is frozen and does not move. But a C6 that fails must be reported as *"did not clear a bar set 500×
above the measured random null"*, not as *"the learned cost does not support planning"* — and the
null must be printed beside the verdict, exactly as §3 prints C1-int's.

### 3.3 CEM is concentrated by design, and that is why it loses to random here

`repair × l3_margin`: random succeeded 12/16, gradient 3/16, **CEM 1/16**. Instrumenting the two
sampling arms to count the candidates they actually evaluate:

| arm | evaluations | **distinct** candidates | coverage |
|---|---:|---:|---:|
| random | 300.0 | **262.4** | 87.5 % |
| CEM | 300.0 | **92.4** | **30.8 %** |

§6.2 initialises CEM "at the relaxed start" — one `π(a⁰, r)` draw whose favoured symbol carries
`exp(3)/(exp(3)+5) = 0.8007` per position — so its 300 samples cluster around a single point and it
re-samples the same candidates. FEU parity is exact and honoured; **effective coverage is not equal,
and was never claimed to be**. On a `d_opt = 1` cohort, where the target is one specific edit, breadth
beats concentration. So "best of {random, CEM}" will in practice be *random* on such a cohort — which
is why §6.3 requires the `d_opt` histogram published and why this cycle stratified the registry.

### 3.4 What the pilot says about C5, and what it forbids

On the fit split, `l3_margin`: **random 12/16, gradient 3/16**. C5 asks whether gradient beats
best-of-{random, CEM}; this points the other way, hard.

> **Nothing is tuned in response.** `PLAN.md` §Rules R1: no threshold, budget, scope or estimand moves
> after the tag. The pilot's function is to prove the arms are *alive and correctly implemented* — all
> 18 spend their full budget, the learned objectives discriminate, the searches move off their
> starts — and it has done that. `PLAN.md` already pre-commits the wording: *"the literature's default
> expectation at long horizon is the opposite; a negative result is published."*

The one thing the pilot legitimately changes is **interpretation**, and only by adding measured
context that must travel with the verdict: the `π_plan` null of §3.2, and the coverage asymmetry of
§3.3. Both are properties of the frozen protocol, measured, not adjustments to it.
