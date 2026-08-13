# Cycle 2 — pre-registration: attributing the C1-int failure

> **This document is written before any number of experiment R-c exists.** Its commit is the
> timestamp: a pre-registration that is not committed carries no verifiable ordering and is worth
> nothing. Rock 3 is closed at `0522a91`; its dated precisions are at `ef5d66f`.
>
> **Nothing in this cycle retro-inserts into Rock 3.** The 1500-step verdicts stand exactly as
> published — **C1 held** (`LB 0.772207 > 0.75`, margin 0.022207), **C1-int failed** (`LB 0.0`
> against a 0.50 hurdle, double-flip rate 0.03333). No threshold, inequality, architecture or grid
> moves. This cycle **explains**; it does not repair, and it re-measures no claim.

## 0. The question, and four candidates

C1 reaches 0.787348 FSM-macro AUROC while C1-int sits at the null of a coherent
specification-blind scorer (`PROTOCOL.md` §3.2a). The Rock 3 permutation ablation established **how**
it fails — the property channel is read (all 360 energies move, 49 of 90 rows change ranking cell)
but **a stranger's property set works as well as the true one**. It did not establish **why**. Four
candidates remain open:

| # | Candidate | How it is tested |
|---|---|---|
| **1** | **Dynamics shortcut** — the model scores from transitions / labels / state marginal, which are identical between spec A and spec B by construction | **R-c**, dynamic-channel permutation |
| **2** | **Under-training** — 1500 steps is 0.41 epoch, and all three head checkpoints peak at the last evaluated step (§3.2b) | **R-d**, 15,000-step learning curve |
| **3** | **Corpus artefact** — the label would be predictable from the trace alone | **R-c**, arm 3 (both channels permuted) |
| **4** | **The objective does not contain what C1-int measures** | **analytically**, §3 below — no run needed |

## 1. R-c — dynamic-channel permutation, symmetric to the property one

### 1.1 What is permuted

The model's inputs fall into three channels:

| Channel | Tensors | Permuted? |
|---|---|---|
| **trace** | `event_dist`, `step_mask` | **never** — it is the object being scored |
| **dynamics** | `state_marginal`, `spec_transitions`, `spec_labels` | arms 1 and 3 |
| **property** | `spec_properties`, `slot_mask` | arms 2 and 3 |

Four arms, one of which is a control — the third is free, the machinery exists:

| Arm | Dynamics | Property |
|---|---|---|
| **0 — identity control** | intact (donor = self) | intact (donor = self) |
| **1 — dynamics permuted** | **permuted** | intact |
| **2 — property permuted** | intact | **permuted** |
| **3 — both** | **permuted** | **permuted** |

**Arm 2 has never been measured on detection.** The Rock 3 ablation permuted the property channel on
the 90-row **intervention** registry, not on `detection.csv`. For the three arms to be comparable on
C1, **all four run on detection**.

### 1.2 Donor tensors are taken wholesale, not recomputed

The donor's dynamics channel is taken **as a block** — its marginal as computed on **its** trace under
**its** FSM. This is not a detail. The alternative — keep this row's trace and recompute its marginal
under the donor's FSM — would produce marginals **dominated by the sink**, because a trace is
generally not a legal walk of a stranger's FSM. The input would then be **out of distribution**, and
an AUROC collapse would no longer distinguish "the model uses the dynamics" from "the input was
degenerate". Taken wholesale, **every tensor presented is a real tensor from the corpus** — precisely
the property that made the Rock 3 property ablation readable.

Consequence: `state_marginal` is shaped `[T+1, 11]`, so the donor must share the **horizon**. The
derangement is therefore drawn **within each horizon stratum** (`{14, 22, 30}`). The row's positive
member receives the donor's **positive** marginal and the negative member the donor's **negative**
one, so the pair structure is preserved.

### 1.3 Permutation and checkpoints

- One **derangement** per horizon stratum, no fixed point, drawn from
  `numpy.random.default_rng(SeedSequence([EVAL_SEED, 3]))` — label **3**, distinct from 0 (C1),
  1 (C1-int) and 2 (the Rock 3 property ablation).
- **One permutation, one reading.** The same derangement serves all four arms and all three seeds, so
  every comparison is paired.
- **Global arm only**, its three head checkpoints. The event-only arm receives neither channel, so
  permutation is undefined for it; its published AUROC, **0.539392**, is the collapse reference.
- **Mandatory control**: arm 0 must reproduce `results/detection.csv` **bit for bit**. Without it, a
  before/after could be measuring a difference in the computation path rather than the permutation.
  This control is what validated the Rock 3 ablation (360/360 energies, max difference `0.0`), and it
  is carried over.

### 1.4 Reading rule — fixed in advance, on numbers already published and frozen

Statistic: the **median FSM-macro AUROC over the three checkpoints**, computed by §3's unchanged
reduction (cell → mean over a spec's tiers → mean over a root's specs → mean over roots).

| Verdict | Condition | Meaning |
|---|---|---|
| **survives** | median **≥ 0.75** | the claim would still clear its pre-registered floor on a stranger's channel |
| **collapses** | median **≤ 0.544759** | indistinguishable from the event-only control's published upper bound, i.e. from a model with no structural input |
| **partial** | strictly between | **published as partial, with the number** |

*Both bounds are already-frozen numbers — C1's floor and the control's upper bound. Neither is chosen
after the fact, and all four raw AUROCs are published regardless.*

**Reading, exhaustive:**

- **arm 1 collapses AND arm 2 survives** → **DYNAMICS SHORTCUT CONFIRMED.** C1 rests on the dynamics
  channel, which is identical between A and B by construction; C1-int ≈ 0 follows mechanically.
  **R-d is not run** — the budget curve becomes a different question.
- **arm 1 survives** → **not a pure dynamics scorer.** Under-training returns as the leading
  candidate and **R-d is gated open**.
- **arms 1, 2 and 3 all survive** → the model scores from the **trace alone** plus something
  correlated with the label: **corpus artefact, to be handled before anything else**, R-d included.
  *Recorded in advance*: this outcome would be in tension with the **event-only** model — which
  receives only the trace — topping out at **0.539392**. A global model with both channels scrambled
  doing what a trace-only trained model cannot would be extraordinary, and the first hypothesis to
  rule out would be **a defect in the permutation machinery itself**, not a discovery.
- **any other combination** → **partial / ambiguous, published as such**, with all four AUROCs.

### 1.5 What is not done

No retraining. No new checkpoint. No threshold touched. `detection.csv`, `intervention.csv`,
`claims_rock3.json` and `ablation_c1int.*` are **not rewritten** — R-c writes its own files.

## 2. R-d — 15,000-step learning curve, conditional

**R-c is the gate.** R-d runs **only if R-c does not confirm the dynamics shortcut**, because a
confirmed shortcut makes the curve moot: a model scoring from a channel that is identical between A
and B will not acquire C1-int by running longer.

If opened: budget raised to **15,000 steps** (10×, about 4.1 epochs), intermediate checkpoints, C1
**and** C1-int recomputed at each rung. Estimated cost **≈ 18 h**, which R-c decides whether to spend.

**R-d cannot re-measure Rock 3's claims.** Its numbers belong to a different budget, hence a different
configuration; they are published beside the 1500-step verdicts, never in their place.

## 3. The fourth candidate — verifiable analytically, and the most explanatory

It needs no run, and it **predicts R-d's outcome**, which is what makes it falsifiable.

### 3.1 The declared objective contains no specification-conditional term

The frozen loss (`PLAN.md`, `PROTOCOL.md` §4.8) is

```
L = mean_pairs[ max(0, m + E_pos − E_neg) ] + α · mean_pairs[ E_pos² + E_neg² ]
```

and **every training pair lives inside a single specification**: both members share `spec_id`. Two
structural facts follow.

1. **The hinge's gradient vanishes at the margin.** Once `E_neg − E_pos ≥ m`, the term is **exactly
   zero** and so is its derivative. Measured in **R3.2b**: the gap converges **to** `m` — the fixed
   point of the loss **is** the margin.
2. **The regulariser is specification-blind.** `α(E_pos² + E_neg²)` only shrinks magnitudes. It
   carries no information about which specification was presented and can create no
   specification-dependent pressure.

**Therefore no term of the declared objective has a gradient that depends on comparing the same trace
under two different specifications.** The objective is fully satisfied by any function that orders
each `(spec, pair)` correctly by `m`.

C1-int measures exactly what the objective never asks for: that `E_A(x) − E_A(y)` and
`E_B(x) − E_B(y)` carry **opposite signs** — a **specification-conditional** ordering.

### 3.2 And the data almost never shows it — measured, not assumed

Measured on the `fit` split alone (R9 permits it) on 2026-08-13, before this pre-registration was
closed:

| Measure | Value |
|---|---:|
| distinct unordered trace pairs in `fit` | **228,120** |
| pairs whose orientation **swaps** between two specifications (any root) | **715** |
| pairs whose orientation swaps between two specifications of the **same `fsm_hash`** — the exact C1-int structure | **12** |

**A first phrasing of this section said "none", and the measurement refuted it.** An intermediate
count at the level of an individual *trace* rather than a *pair* gave 545 traces carrying opposite
labels under two specs of one root — which is **not** the C1-int structure, that being a pair whose
roles swap. The correct figure is **12 out of 228,120**, i.e. **0.005 %**, about **one in 19,000**.

So the contrast is not absent; it is **negligible**. And even on those 12, the loss still rewards no
**inversion**: it only ever compares the two members of one pair inside one specification.

### 3.3 What this candidate implies, and the prediction that makes it falsifiable

If this is the cause, **C1-int fails neither by under-training nor by shortcut**: *the objective does
not contain the thing C1-int measures.*

> **Prediction, to be confronted with R-d if it is run: raising the budget to 15,000 steps will not
> make C1-int pass.** A model trained ten times longer on the same objective converges *harder* onto
> within-specification discrimination, and will not acquire a conditional ordering it was never asked
> for. **If C1-int rises markedly at 15,000 steps, this candidate is refuted.**

### 3.4 This is the second instance of an argument the repository already carried

[`positioning.md`](positioning.md) §4 says, about C5:

> *"A margin loss trains the energy to **discriminate**, not to **be descendable**. So if gradient
> inference later fails, the honest conclusion is not 'gradient planning fails' but 'the energy was
> trained for something else'."*

The second instance has the **same shape** on a different axis:

> **A margin loss trains the energy to discriminate *within* a specification, not to be *conditional
> on* the specification.** If C1-int fails, the honest conclusion is not "the energy does not read the
> properties" but "the energy was trained for something else".

Both times the pattern is identical: **the fixed point of the objective does not contain the property
being claimed.** It is the same critique applied once to *descendability* and once to
*conditionality*. That it arrives twice, independently, is a reason to treat it as a **property of the
margin loss** rather than an ad hoc excuse for this particular failure.
