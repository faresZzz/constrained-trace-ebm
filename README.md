# constrained-trace-ebm

**Energy-Based Verification and Repair of Constrained State-Machine Traces.**
Inspired by the public framing of [Logical Intelligence's Kona](https://logicalintelligence.com/kona-ebms-energy-based-models)
energy-based reasoning model, with symbolic verification as ground truth.

A learned energy `E_θ(spec, trace)` reads a finite-state machine's transition table and its temporal
specification as **inputs**, and scores execution traces: low energy for valid traces, high energy for
traces that violate a constraint. Because the energy is a sum of per-step terms it also points at
*where* the trace went wrong; because it is differentiable in a relaxed event space, a faulty trace
can be **repaired by gradient descent** — with an exact symbolic checker verifying every repair.

The concrete testbed is the control logic of small hardware IP blocks: a two-master bus arbiter, a
valid/ready handshake interface, and a bounded FIFO. All three are written from scratch and entirely
synthetic. A trace is a simulation; the natural picture is a waveform with the per-cycle energy
plotted underneath it.

> **Status — phase 3 of 6 complete.** The ground-truth core, the frozen corpus and the learned energy
> are built and tested. The `pre-registration` tag was posted at M3; the first training run is at M4,
> **four days later, proved by machine**. **The first two claims are measured.**
>
> **C1 holds by a thin margin** — one-sided 95% bootstrap lower bound `0.772207` against a
> pre-registered floor of `0.75`, a margin of **0.022207**, with a point gain of `0.247956` over the
> event-only control. *The margin is quoted with the claim every time; "C1 passes" alone misreports
> it.* The global arm was **still improving when its step budget ran out**, so the bias runs against
> it and the margin is more likely understated than inflated ([PROTOCOL.md](PROTOCOL.md) §3.2b–c).
>
> **C1-int fails** — lower bound `0.0` against a `0.50` hurdle, double-flip rate `0.03333`, measured
> on a cohort that sits **entirely at horizon 14**. A declared permutation ablation locates the
> failure: the specification channel is read, but a stranger's property set works as well as the true
> one. Numbers in `results/`, method in [PROTOCOL.md](PROTOCOL.md) §3.1–§3.2.
>
> C2 to C6 are **not** measured. Every number in their rows below is a target, and is marked as such.

## Motivation — why a learned energy, when an exact checker exists?

This is the question the project is built around, and the honest answer is narrower than the
attractive one.

There are three ways to score a trace against a specification:

| | What it is | Cost |
|---|---|---|
| **L1** exact, non-differentiable | the symbolic checker: derive states from events, run the property monitors | linear |
| **L2** exact, **differentiable** | propagate the **joint** (FSM state × product-monitor state) law under a relaxed event distribution; satisfaction probability by forward algorithm | polynomial, under declared bounds |
| **L3** learned, spec-conditioned | `E_θ(spec, trace)` — the object of study | one forward/backward pass |

An earlier draft of this project claimed L3 generalises where the exact methods cannot. **That was
false.** The property grammar is fixed and small, so a *generic* monitor compiler handles every
specification expressible in it — L1 and L2 generalise perfectly across the grammar.

What L3 actually offers, stated as narrowly as it deserves: given an exact dynamics rollout, it
**amortises the property-monitoring and satisfaction computation** into a single pass from the raw
property encoding, and **induces that computation from examples** instead of being handed the
compiler. That is a neural-algorithmic-reasoning question, and it is the real content here. L2 is
kept as an **exact-objective control** — not a skyline, since an exact objective is not the easiest
one to optimise, and a smoother learned surrogate may descend better than the exact one.

### Verification, and then planning

A goal is written in the same property language as the constraints — `Reach(props, k)`, "some state
within `k` steps satisfies every prop in `props`" — occupying one more slot, flagged `goal` instead
of `constraint`. `props` is a frozenset just as in `Never`, of which `Reach` is the temporal dual.
It therefore reaches the model through exactly the channel the constraints use: no goal-conditioning
mechanism, no architecture change.

That turns the same machinery into a small, exactly-verifiable instance of energy-based planning:

| | here |
|---|---|
| world model | the finite-state machine — **known and exact**, so a planning failure cannot be blamed on a learned model |
| cost | `E_θ(spec, trace)`, with constraints *and* goal read as inputs |
| planner | gradient descent on the relaxed action sequence |
| certification | the exact symbolic checker |
| optimality reference | exact product-automaton search, returning the **shortest** valid plan |

That last row is what makes the result a planning result rather than a validity score: success is
reported together with how far the produced plan is from the optimal one. And because the dynamics
are exact, this setting isolates one half of a question the model-based RL literature usually cannot
separate — *is gradient planning hard because of the model, or because of the cost?* Here only the
cost is learned. The sibling project `structured-latent-dynamics` isolates the other half.

Goals are generated so that they are not free: a goal satisfied by the initial state, by a
two-step trace, or by doing nothing is rejected, and **at least one shortest goal-reaching plan must
violate a safety constraint**, so the planner has to work around it.

Related background: energy-based learning ([LeCun et al. 2006](http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf)),
gradient descent on relaxed structured outputs ([SPEN, Belanger & McCallum 2016](https://arxiv.org/abs/1511.06350)
— prior art on this inference mechanism, discussed in [docs/positioning.md](docs/positioning.md)),
and energy minimisation as planning ([LeCun 2022](https://openreview.net/forum?id=BZ5a1r-kVsf)).

## Architecture

```
FSM family + properties  ──►  exact symbolic oracle (L1)  ──►  labels + violating step
        │                              ▲
        ├──► positive traces           │ verifies every generated negative
        └──► negatives, 3 hardness     │ and every attempted repair
             tiers (T1/T2/T3)          │
                     │                 │
                     ▼                 │
     soft rollout ──► (spec, trace) ──► E_θ = Σ_t Σ_p e_{t,p} ──► detection
          │                                      ├──────────────► argmax_t e_t   (localisation)
          └──► L2 exact differentiable  ─────────┴──────────────► ∇E_θ           (gradient repair)
               objective (control)
```

Negatives are graded, and every metric is reported per tier — the tiers *are* the experiment:

| Tier | Construction | What it tests |
|---|---|---|
| **T1** | an event undefined from the current state | table lookup |
| **T2** | every event legal, the path reaches a forbidden state | reachability |
| **T3** | every event legal, no forbidden state, a bounded-response deadline (`k ≥ 4`) is missed | **whole-trace reasoning** — a 2-step window cannot see it |

Every FSM family carries both a reachable forbidden state and a legally violable deadline, so all
three tiers exist in every family and the tier is never confounded with the family. Every T2/T3
negative is paired with a positive built from the same steering procedure, so a model cannot separate
them by recognising the generator's fingerprint instead of doing the deadline arithmetic.

## Usage

A virtual environment (managed by `uv`) must always be used.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
ctebm data --seed 0
```

Tests follow a two-sided contract: each changed behavioural unit has an independently known positive
result and a falsifying or rejected case at the boundary it is meant to enforce. This prevents a
test from passing merely because the implementation accepts every input or ignores its verdict.

## Results and pre-registered predictions

**C1 and C1-int are measured; C2 to C6 are not.** Predictions were frozen before any run — the
`pre-registration` tag is at M3, and the first training run is at M4, four days later, proved by
machine. Decision rules — estimand, metric, minimum effect, confidence method, resampling unit,
alpha, success inequality — are in [PROTOCOL.md](PROTOCOL.md) §3. The resampling unit is the
held-out FSM root (`fsm_hash`), not a specification, trace, or optimiser seed.

> **C1 clears its pre-registered floor by a THIN margin, and that margin is part of the result.**
> One-sided 95% bootstrap lower bound **0.772207** against a floor of **0.75** — a margin of
> **0.022207**. The alternative reading of the same reduction (AUROC pooled across a
> specification's tiers rather than averaged over them) moves the point estimate by **0.0124**, and
> **its lower bound was not computed**, because `detection.csv`'s frozen per-`(spec, tier)` key does
> not carry the cross-tier comparisons that would be needed. *Never write "C1 passes" without the
> margin beside it.*
>
> **C1-int's 30 quadruples all sit at horizon 14.** The failure is measured at a single horizon, and
> the statement carries that: nothing here says how the within-spec ranking behaves at horizons 22
> or 30.

| # | Prediction | Falsification | Status |
|---|---|---|---|
| C1 | separates valid from invalid on **structurally unseen** specifications, beyond an event-only control | at the bar ⇒ *structural generalisation failed*; the cause is not asserted without an ablation | ✅ **held, thin margin** — `LB 0.772207 > max(0.75, 0.544759)`, margin **0.022207**; point gain **0.247956** ≥ 0.10. ⚠️ **Under-training runs against this arm** — all three `global` checkpoints peak at the **last evaluated step** (`best_step = 1500/1500`) — so **the margin is more likely understated than inflated** (§3.2b–c). |
| C1-int | the score tracks the **property encoding**: with the FSM held identical and only the properties swapped, the within-spec ranking flips | at the hurdle ⇒ the score does not track the properties | ❌ **failed** — `LB 0.0` against a 0.50 hurdle; double-flip rate **0.03333**, sitting at the null of a *coherent specification-blind* scorer (0) and slightly above it, **not** below the 0.25 random null — the two inequalities are structurally anti-correlated, so 0.25 is the wrong reference ([PROTOCOL.md](PROTOCOL.md) §3.2a). **Horizon 14 only** |
| C2 | per-step energies localise the violation witness **beyond a tier-and-horizon position prior** | does not beat that prior ⇒ no localisation signal | ⬜ not measured |
| C3 | on T3, global scoring beats a local-window arm differing **only** by receptive field | local wins or ties ⇒ global scoring showed no advantage under this protocol | ⬜ not measured |
| C4 | gradient repair of oracle-invalid traces within a fixed edit budget | below the bar, or edits far above the optimum ⇒ the landscape does not support repair | ⬜ not measured |
| C5 | at equal forward-equivalent budget, gradient repair beats random and CEM search, **for the margin-trained energy** | the literature's default expectation at long horizon is the opposite; a negative result is published | ⬜ not measured |
| C6 | from the prior alone, gradient descent **plans**: it produces an action sequence reaching a declared goal without violating any constraint, and near-optimally | goal unreached, or plans far longer than the exact shortest plan ⇒ the learned cost does not support planning at this budget | ⬜ not measured |

> ### The most citable result of this rock is about the *control*, not the model
>
> **Theorem ([PROTOCOL.md](PROTOCOL.md) §4.1.1).** *Any C1-int registry satisfying §4.1 is 100 % T2,
> and can contain no T1 and no T3 quadruple.*
>
> *Proof.* A and B share the FSM, the labelling, every `RespondWithin` and the `Reach`, and differ in
> exactly one `Never`. If `y` is invalid under A and valid under B, it cannot have violated a
> transition, a `RespondWithin` or the `Reach` — each is identical between the two specifications, so
> `y` would be invalid under B as well. Its only remaining violation is `Never(P_A)`, which is the T2
> construction; symmetrically for `x` under B. ∎
>
> The frozen registry measures **30/30 T2**, confirming the theorem rather than discovering it. So
> C1-int is structurally confined to the safety tier and is **blind to T3 — the very tier where the
> specification channel demonstrably carries the ordering.** A near-zero flip rate is therefore
> weaker evidence about the model than it appears, and **no training budget can change which tier the
> control probes.** This does not mean the control cannot succeed — 7 of 90 rows flipped — but a
> control confined by construction is information about the control.


C5 is deliberately scoped to the margin-trained energy. Two architectures that would be the natural
rescue attempts if it fails — training end-to-end through the unrolled optimiser, and an input-convex
energy — are **named in advance in [ISSUES.md](ISSUES.md) and were not run**. A negative C5 therefore
means *this energy, trained this way, does not support gradient repair better than sampling* — not
that gradient-based repair fails in general. The L2 exact-objective control is what distinguishes the
two: if gradient descent succeeds on the exact objective and fails on the learned one, the failure is
in the learned landscape rather than in the problem's geometry.

> ### The model reads the specification — the repository's first clear positive
>
> On **T3** — the tier whose violation is a *missed bounded-response deadline*, and therefore the one
> tier that cannot be decided without reading a `RespondWithin` — scrambling the
> specification-property channel between rows drops detection from **0.5972 to 0.5439**, marginally
> *below* the frozen collapse band of `0.544759`, i.e. down to the event-only control's level.
> Scrambling the **dynamics** channel instead **raises** T3, by +0.032 / +0.049 / +0.053. Every
> effect is consistent in sign across all three checkpoints.
>
> The specification channel is not decoration. On the tier that needs it, removing it **destroys**
> detection; on that same tier the dynamics channel is mildly **misleading**. This is the first
> measurement in this repository showing the learned energy using its specification input for what
> the input is for.
>
> **Status, stated once**: measured in R-c ([`attribution-results.md`](docs/attribution-results.md)),
> **exploratory and post-hoc**. The pre-registered statistic was the overall median, whose reading
> was `partial`. This carries no threshold and gates no claim. It is reported as a result because the
> effect is large, directional and seed-consistent — not because it was declared in advance.

**What C1 does not establish, scoped in advance.** [PROTOCOL.md](PROTOCOL.md) §4.2 says it before the
measurement: beating the event-only control shows the model uses *more than event statistics*, and
"the property-specific evidence comes from **C1-int**, not from C1". C1-int is exactly the half that
failed. The 0.248 gain over the control is **not** evidence of property-specific reasoning.

**Why C1-int failed — an ablation, declared before it was run.** The protocol forbids asserting a
cause without an ablation that identifies it. One was declared in full — design, permutation, and
numeric reading bands — and then executed with no retraining and no new checkpoint: the same 90 rows,
the same three checkpoints, the specification-property channel permuted between rows by a fixed
derangement. The reading is **`R-a`**: permuted flip count **11** against a pre-declared band of
`[2, 12]`, permuted "neither" count **6** against `[2, 10]` — both inside, so the pairing has no
effect. Scoring each row against *itself* reproduces the original registry bit for bit (360/360
energies, max difference `0.0`), which is what makes the comparison mean anything.

The specification channel is **not** an unused input: all 360 energies move under permutation, 49 of
90 rows change their ranking cell. What the ablation shows is sharper — **a stranger's property set
produces flip statistics indistinguishable from the true one.** The real property-to-trace
correspondence buys nothing over a random one. So C1-int fails through *non-use in a trace-specific
way*, not through a sign or calibration error. Three limits travel with that: the permuted flip count
moved **up** (7 → 11, 1.6σ, inside the band — no detectable difference, and certainly not
"permutation does better"); on a count of 6 the noise is ±4.7, so "unaligned rather than inverted" is
consistent with the data rather than proved by it; and the permutation touched the intervention
registry only, so what it says about C1 is an inference from the shared encoder, not a second
measurement. Numbers: `results/ablation_c1int.json`, `results/ablation_c1int.csv`.

Thresholds and metrics are not moved after the fact; any protocol revision is a visible commit
explaining why. A measurement that contradicts the premise of this repository is published as
measured — C1-int is that case, and it is reported at the same weight as C1.

**Disclosure, kept visible rather than filed away.** While building the evaluation, a smoke test was
run against the `test_structural` split to check that the scoring path worked, when the `dev` split
answered the same question at the same cost and [PROTOCOL.md](PROTOCOL.md) R9 confines such reads to
train/dev. It printed a paired ranking accuracy on 256 pairs of one checkpoint. No design decision
followed it: the reduction, the bootstrap, the success inequalities, the arm set and both CSV schemas
were fixed in writing before that script ran. The cost is that a reader who could have deduced this
from the procedure must now take the ordering on trust — which is why it is stated here rather than
in an internal log.

## Aggregates hid the mechanism three times — read this before quoting any headline number

Every headline in this repository is a macro-average, and on this project the macro-average was
**wrong about the mechanism** three times running:

1. **C1's FSM-macro AUROC cancelled tiers that depend on opposite channels.** T1 leans on the
   dynamics input (scrambling it costs 0.242); T3 leans on the specification input and is mildly
   *hurt* by the dynamics one. The overall permutation reading came out `partial` precisely because
   the mean of those two is uninformative about either.
2. **C1-int's flip rate hid that the control probes a single tier** — and, by the theorem in
   [PROTOCOL.md](PROTOCOL.md) §4.1.1, *can only ever* probe that one. A 0.0778 aggregate looks like a
   statement about the model; ventilated, it is a statement about the control's construction.
3. **Carried over, not measured here**: in the sibling repository `structured-latent-dynamics`, the
   median of `m_low` may be masking a variance effect in the same way. That is an open question
   inherited from this pattern, **not a finding of this repository**, and it is recorded as a
   hypothesis to test there rather than a result.

**Ventilation is not a precaution taken after the fact; it is the measurement.** An aggregate that
has not been broken down against the mechanism it claims to summarise is a number, not a result.

## Limitations

Stated up front, because several of them were mistakes caught during an adversarial review of the
plan, and the correction path is visible in [SAME-PAGE-LOG.md](SAME-PAGE-LOG.md).

- **Results are scoped to a sub-grammar.** Generated specifications use `Never` and `RespondWithin`
  only; `NextImplies` is excluded this cycle.
- **Toy scale**: at most 10 minimal states, horizons in `{14, 22, 30}`, bounded property count and
  deadline length (`k ≤ 10`).
- **The exact methods generalise across the whole bounded grammar.** L3's contribution is
  amortisation and induction from data, not a capability L1 and L2 lack.
- **The exact planner is unbeatable at this scale.** C6 never claims better planning: the
  product-automaton search is exact and takes milliseconds. The claim is that a *learned,
  spec-conditioned cost* supports gradient planning at all, and by how much it falls short of the
  known optimum.
- **L2 is a control, not a bound** — a smoother learned energy may optimise better than the exact one.
- **The inference mechanism is prior art** (SPEN, 2016). The differentiators — sequential traces under
  temporal properties, the specification as a per-instance input, an exact oracle — are real but
  narrow.
- **Localisation is not free.** Under global supervision the allocation of the summed energy across
  steps and properties is mathematically unidentifiable; it is measured as a diagnostic, not claimed
  as a property of the architecture. Property-axis localisation is out of scope this cycle.
- **Gradients are not unique to an energy** — a differentiable classifier's logit yields them too,
  which is why one is included as a control arm.
- **The repair arms do not search identical spaces.** All are judged on snapped candidates from the
  same Hamming ball, but the gradient arm's soft iterates are not confined to it.
- **Exact dynamics removes learned-model exploitation, not off-manifold behaviour of the learned
  energy.**
- **No diffusion baseline**, though it is the nearest architectural competitor; no
  autoregressive-transformer baseline. All declared in
  [ISSUES.md](ISSUES.md) rather than omitted silently.
- **C5 may simply fail**, and would be published as such.

## Documents

| File | What it is |
|---|---|
| [PLAN.md](PLAN.md) | the plan: claims, model design, rocks and their proofs |
| [PROTOCOL.md](PROTOCOL.md) | the frozen measurement contract: bounds, decision rules, controls, budgets, registries |
| [docs/positioning.md](docs/positioning.md) | why an energy and not SAT/planner/transformer/diffusion/neuro-symbolic; the CRF and Hopfield objections; SPEN as prior art |
| [ISSUES.md](ISSUES.md) | everything deliberately deferred, and why |
| [SAME-PAGE-LOG.md](SAME-PAGE-LOG.md) | the adversarial plan review: 150 findings across 7 rounds, none rejected |

## License

MIT — see [LICENSE](LICENSE).
