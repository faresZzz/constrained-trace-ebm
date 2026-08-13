# PLAN — constrained-trace-ebm

**The binding plan.** What gets built, what gets claimed, and how each claim is proved.
Companions: [PROTOCOL.md](PROTOCOL.md) (the frozen measurement contract — every number lives there),
[OBJECTIFS.md](OBJECTIFS.md) (the French charter: why, and who decided what),
[docs/positioning.md](docs/positioning.md) (the literature defence),
[ISSUES.md](ISSUES.md) (what is deliberately out of scope).

*Revision 8. Seven rounds of adversarial review with Codex — **150 findings, none rejected**, verdict
`SAME PAGE` — then two scope decisions taken with the user afterwards. Round 1 corrected three
foundational errors (the "L2 skyline" framing, a mathematically wrong soft rollout, and an overstated
generalisation claim); round 2 made every control executable rather than named; round 3 forced the
decision rules into numbers; rounds 4–6 closed a leak that would have handed L3 the computation it
claims to induce and a candidate prior that would have manufactured C5; round 7 confirmed. Then: C5
was scoped to the margin-trained arm, and goal-conditioned planning was **reinstated as C6** once the
missing piece — how a goal enters the model — was actually specified. Revision 8 replaces the small
rejection-sampled Rock-2 corpus with an offline, constructive, canonicalised and diversity-audited
corpus, and makes the C1-int intervention a guaranteed held-out cohort rather than an accidental
post-hoc find. Full trail:
[SAME-PAGE-LOG.md](SAME-PAGE-LOG.md).*

---

## Core Focus

Test whether a **learned, spec-conditioned energy** can **induce from data** what an exact monitor
compiler plus dynamic program computes exactly on state-machine traces — with an exact symbolic
oracle as ground truth — and whether the induced landscape supports **gradient-based trace repair and
goal-directed planning under constraints**.

**What the honest claim is not.** The property grammar is fixed and small, so a *generic* monitor
compiler handles every specification expressible in it, including unseen ones: L1 and L2 generalise
perfectly across the grammar. ("The grammar" always means the **`M_MAX`-accepted bounded grammar** —
a spec whose compiled product monitor exceeds `M_MAX` is outside what this project handles, and is
rejected rather than truncated.) L3 offers something narrower, and narrower than an earlier phrasing
of this plan claimed: **given an exact dynamics rollout**, it amortises the **property-monitoring and
satisfaction** computation into one forward/backward pass from the raw property encoding, and
**induces that part** from examples instead of being given the compiler. It does not amortise the
whole computation and is not asked to induce FSM semantics. It also yields a **smooth** objective
which, precisely because it is inexact, may be easier to descend than the exact one.

## What this project is, and is not

An exploratory research prototype and PhD-application portfolio piece. Not a conference submission,
not a Kona reproduction, not a claim to beat a model checker. A published negative result with a clean
protocol is a success; an impressive number without exact ground truth is a failure.

Positioning line everywhere: *inspired by the public framing of Logical Intelligence's Kona
energy-based reasoning model; symbolic verification as ground truth*.

## Declared numeric bounds

Auditable constants, fixed here so complexity and scope are checkable rather than verbal.

| Constant | Value | Why |
|---|---|---|
| `MAX_STATES` | 10 | enough structural headroom for the diversity census; practical only after replacing factorial canonicalisation |
| `T_MAX` (horizon) | 30 | permits longer dependencies while keeping the bounded product DP tractable |
| `P_MIN` (properties per spec, minimum) | 1 | a spec with no properties is satisfied by every legal walk, so it carries no tier and measures nothing |
| `P_MAX` (properties per spec) | 3 | conjunction is exponential in property count |
| `RESPOND_K_MIN` | 4 | prevents every response obligation from collapsing to a one-step local pattern |
| `GOAL_K_MIN` | 2 | excludes initial-state and one-step goals |
| `K_MAX` (deadline) | 10 | matched to the longer horizons while remaining bounded |
| `M_MAX` (compiled product-monitor states) | 128 | hard ceiling measured after compilation; generation rejects any spec exceeding it |
| `SINK` (rejecting sink sentinel) | `-1` | outside the real state vocabulary |

The generated horizon mixture is exactly `{14, 22, 30}`; horizon is sampled and balanced as a corpus
factor, never inferred from the split or held constant. Deadlines are likewise distributed inside the
declared `K_MAX`, with every deadline lying inside its trace horizon. Raising `P_MAX` is deliberately
rejected this cycle: diversity comes first from multiple property assignments per FSM and varied
horizons, not from an uncontrolled product-monitor explosion.

L2 complexity is then `O(T · |S| · |Σ| · |M_spec|)` with `|S|` **including the rejecting sink**, and
every factor bounded above. Polynomiality is a consequence of these bounds, not a general result.
The validator enforces every bound at **every L1 and L2 entry point**, not only at generation.

### What L3 receives — the induction scope, decided

**L3 is given the unconditional, dynamics-only FSM-state marginal** from the soft rollout — the
distribution over real states plus the sink, including rejected mass. **No monitor-derived quantity
is exposed**: not the monitor state, not the survival probability, not any satisfaction-conditioned
marginal. Handing L3 any of those would hand it the computation it is claimed to induce.

Both consequences are stated because they cut in opposite directions: the induction claim **narrows**
to inducing the property-monitoring and satisfaction computation given exact dynamics, and the
**exact-world-model exemption stays valid** because dynamics are identical and exact across L2 and
L3. The harder alternative — L3 induces propagation itself — is in `ISSUES.md` as future work.

### Goals: planning, not only verification

A **goal** is expressed in the property language already in use, as one more slot flagged `goal`
rather than `constraint`:

```
Reach(props: frozenset[str], k: int)   "some state among indices 0..k satisfies every prop in props"
```

**`props` is a frozenset, exactly like `Never`'s**, because `Reach` *is* `Never`'s temporal dual:
`Never(props)` forbids that conjunction of labels at every state, `Reach(props, k)` requires it at
some state within the deadline. Taking a set costs nothing, keeps one shared shape for the two
label-conjunction classes, and lets a goal name a conjunctive target state without new machinery.
Same truncation rule as `RespondWithin`: a trace ending before state index `k` leaves the goal
*pending*, not violated.

Its monitor is a countdown plus a done flag (`k + 2` states, far under `M_MAX`), compiled by the same
product-monitor compiler as everything else. **The goal therefore enters L3 through exactly the same
channel as the constraints** — no goal-conditioning mechanism, no architecture change. That missing
specification is why goal-conditioned synthesis was cut in review; supplying it is what brings it
back, as **C6**.

This is what makes the project an instance of planning rather than verification tooling: the FSM is
a **known, exact world model**, the energy is the **cost**, and gradient descent on the relaxed event
sequence is the **planner** — with an exact checker certifying every plan and an exact
product-automaton search supplying the **shortest** valid plan as the optimality reference.

Two generation invariants keep it from being trivial:

- **Non-vacuity**: a goal satisfiable by the initial state, by a trace shorter than two steps, or by
  an all-idle trace is rejected; the whole deadline must lie inside the horizon.
- **Genuine trade-off**: exact search must prove
  `cost(goal alone) < cost(goal + constraints)`, so every shortest safe plan pays a strict cost for
  respecting the specification. This is the planning analogue of the permissive-FSM /
  restrictive-property invariant that makes the hardness tiers non-trivial.

## The three levels

| Level | What | Role |
|---|---|---|
| **L1** exact, non-differentiable | derive states from events, run the property monitors | ground truth for labels and fault location |
| **L2** exact, differentiable | propagate the **joint** (FSM state × product-monitor state) law under a factorised event distribution; satisfaction probability by forward algorithm | **exact-objective control** |
| **L3** learned, spec-conditioned | `E_θ(spec, trace)`; transition tensor and properties are **inputs** | the object of study |

**L2 is a control, not an upper bound.** An exact objective is not the easiest to optimise; a smoother
learned surrogate can beat it at descent. It is compared under identical initialisation, optimiser,
budget and stopping rule, and **crossed with {gradient, random, CEM}** — one L2-gradient row cannot
separate objective quality from inference quality. Failure on L2 is scoped to *this relaxation and
this protocol*, never to "the problem geometry".

### L2, stated precisely

The relaxed object is a **mean-field law over event sequences**, `q(a₀..a_{T−1}) = ∏_t softmax(z_t)`.
L2 computes `P_q(spec satisfied)` exactly under that law by:

- compiling the **product monitor** of the spec's properties (a single deterministic monitor whose
  state is the tuple of individual monitor states; `RespondWithin` tracks the **oldest outstanding
  deadline**);
- propagating the **joint** law over (FSM state × product-monitor state) — marginal propagation is
  *not* exact, because the two correlate, and conjunctive satisfaction is *not* the product of
  per-property probabilities, because properties share event choices;
- completing the partial transition function with an **absorbing rejecting sink**, counted inside
  `|S|`, so mass on undefined events is a violation rather than silently renormalised;
- working in the **log semiring**, with the exact zero-mass verdict kept separate from the numerically
  stable energy, and gradients evaluated only at documented interior logits (`−log P` is `+∞` on an
  invalid hard trace, and epsilon clamping destroys exactness).

**L2 has no exact per-property attribution.** It provides an exact temporal survival decomposition
over steps. Per-property targets come from the **oracle on hard single-violation traces**, never from
L2's soft support, which may violate other properties.

## Trace semantics

Traces are **event-only**. A trace *is* a sequence of events; states are derived by running the FSM,
and post-failure behaviour is represented by the **rejecting sink**, not by a re-simulated suffix.

- **T1 is redefined**: an illegal step is an event **undefined from the current state**. There is no
  "legally re-simulated suffix" requirement — once the sink is entered, the run stays there.
- `Trace.states` is an **optional derived cache** kept for readability and figures. When present it
  must be vocabulary-valid up to the first undefined event, with the `SINK = -1` sentinel permitted
  only from that event onward — a rejecting sink has no representation among the ten real states.
  L1 derives states itself; a disagreeing cache is a **representation error** raised by the validator,
  never a factor in the semantic verdict. Identical event sequences always receive identical verdicts.
- A central validator runs before any check: `states[0] == initial`, `len(states) == len(events)+1`,
  event and state vocabulary membership, bounded positive `k`, non-empty `Never` sets, known property
  symbols, well-formed FSM labels and transitions.
- **Empty traces and zero-length prefixes are forbidden.** A `Never` violated at the initial state has
  no witness in `[0, T−1]`; the validator rejects the degenerate case rather than inventing an index.

## Data and ground truth

Phase ① (three IP-block FSM families — 2-master bus arbiter, valid/ready handshake, bounded FIFO —
three property classes, exact oracle, tiered negatives, distribution-matched positives, CLI
`ctebm data`) is built: 52 tests, validator 0 FAIL. Every family carries a reachable forbidden state
**and** a legally violable deadline, so every tier exists in every family.

| Tier | Construction | What it tests |
|---|---|---|
| **T1** | one event undefined from the current state | table lookup |
| **T2** | every event legal, the path reaches a forbidden state | reachability |
| **T3** | every event legal, no forbidden state, a `RespondWithin` deadline (`k ≥ 4`) is missed | whole-trace reasoning |

T3 is `RespondWithin` only: a `NextImplies` violation is visible inside the local baseline's window.

**Counterfactual pair coupling contract** (executable, audited — the current pairs are only
*distribution-matched*, since each member is sampled independently). For every T2/T3 negative:
same canonical spec, same horizon, same declared regime, same `target_property_id`, **shared prefix up
to the decisive event**, event-level Hamming distance of exactly 1 at that event, and **opposite L1
verdicts**. Executions may diverge in state after the decisive event; the contract is on events. Any
spec that cannot satisfy it is rejected from the corpus, not silently paired.

**T1 pairing.** Each T1 corruption is paired with **its own original legal trajectory** under one
declared regime, which simultaneously fixes the missing T1 positive cohort and satisfies the
same-spec/same-horizon requirement on contrastive pairs.

**Witness positions are randomised** across declared feasible positions, and their histograms are
audited per spec, tier and label — otherwise shortest-path T2 and early-trigger T3 make the witness
position predictable from spec and tier alone.

**Index space.** Every `violation_index` is a step index in `[0, T−1]`; a violation witnessed at state
index `i` is imputed to step `max(0, i−1)`. For `RespondWithin` the witness (deadline) and the trigger
differ: **witness localisation is primary**, trigger localisation reported separately, never conflated.
Localisation is evaluated only on **single-violation instances**.

## Claims

Metrics reported per tier × split × regime, with specifications nested inside their FSM. Headline
uncertainty is obtained by **cluster bootstrap over held-out FSM identities**: all specs, traces and
C1-int rows belonging to one FSM move together in a resample. Treating the three specs of one FSM as
three independent units would understate uncertainty. Model-seed variance is secondary; ±1 SE is
shown on every curve.

**Preregistration order.** Thresholds cannot be set from learned controls that do not exist yet, so
every decision rule — estimand, metric, minimum effect, confidence method, resampling unit, alpha and
success inequality — is **written as numbers now**, in [PROTOCOL.md](PROTOCOL.md) §3. Any calibration
uses a **train/dev-only** phase, including a **fixed-task L2 optimisation pilot**, run before the
`pre-registration` tag and **without consulting any structural-test outcome**.

| # | Claim | Executable controls | Falsification |
|---|---|---|---|
| **C1** | The learned energy separates valid from invalid on structurally unseen specs | a capacity-matched **event-only** model (raw events, no states, no spec) — "trace-only" is ambiguous now that L3 receives dynamics-derived states | fails ⇒ *structural generalisation failed*; no cause asserted without an ablation identifying it |
| **C1-int** | The score responds to the **property encoding** specifically | **within-spec ranking flip** on quadruples `(trace_x, trace_y, spec_A, spec_B)` where **A and B share the identical FSM, labelling, `RespondWithin`, and `Reach`, and differ only in one `Never` conjunction**, so each trace's derived state input is bit-identical across the two; the L1 labels swap, and success requires `E_A(x) < E_A(y)` **and** `E_B(x) > E_B(y)` | at the hurdle ⇒ the score does not track the properties; absolute cross-spec energies are never compared, since same-spec margin training leaves an arbitrary per-spec offset |
| **C2** | Per-step energies localise the violation witness **beyond the declared tier-and-horizon prior** — it cannot exclude a spec-conditioned positional shortcut, which would need a control not run this cycle | executable **position-only** baseline; ground truth is `Verdict.violation_index`, never `corrupted_index`; pre-declared `e_{t,p}` → witness readout (a property-order invariance check is a diagnostic, with no threshold) | does not beat the position-only baseline ⇒ the energy carries no localisation signal beyond the witness-position prior |
| **C3** | On T3, the global energy beats the local-window arm | the local arm matches the global arm in encoder, capacity, data, spec access, loss, tuning grid **and aggregation**, differing **only** by a receptive-field mask; the decoy audit must pass or C3 is descriptive only | local wins or ties ⇒ *global scoring showed no advantage under the frozen protocol* — no claim about family difficulty |
| **C4** | **Margin-trained L3 under gradient** repairs an oracle-invalid trace within a fixed edit budget | minimum-Hamming-cost product search as the optimal-repair reference, itself verified against brute force; L2 and classifier-logit cells are **controls only** | below the bound, or edits far above the optimum ⇒ the landscape does not support repair at this budget |
| **C5** | For the **margin-trained** energy on the frozen corpus, horizons and repair protocol, **gradient beats that same energy's random and CEM arms** at equal budget | L2 × {gradient, random, CEM} and the classifier-logit arm, both **strictly controls**, never the evidence | the literature's default expectation at long horizon is the opposite; a negative result is published |
| **C6** | **Margin-trained L3 under gradient plans**: from the prior alone, it produces an action sequence that **reaches a declared goal without violating any safety constraint**, and does so near-optimally | the exact product-automaton search supplies both existence and the **shortest** valid plan; L2 and classifier-logit cells are controls | goal not reached, or plans far longer than optimal ⇒ the learned cost does not support planning at this budget |

### Measured outcomes — C1 and C1-int (2026-08-13)

Recorded here, in the same table's own file, so a reader meets the result where the claim is stated
rather than in a separate report. Full numbers in `results/claims_rock3.json`; provenance in
`results/detection.run_config.json` and `results/intervention.run_config.json`.

| # | Outcome | Numbers |
|---|---|---|
| **C1** | **Held, by a thin margin** | one-sided 95% bootstrap `LB = 0.772207` against `max(0.75, 0.544759) = 0.75` — **margin 0.022207**; point gain over the event-only control `0.247956 ≥ 0.10`; 60 held-out FSM roots, `B = 10000`, `alpha = 0.05`, paired index draw, median over three checkpoints. ⚠️ **Under-training runs against this arm** — all three `global` checkpoints peak at the **last evaluated step** (`best_step = 1500/1500`) — so **the margin is more likely understated than inflated** (§3.2b–c). |
| **C1-int** | **Failed** | `LB = 0.0` against a 0.50 hurdle; double-flip rate **0.03333**, at the null of a *coherent specification-blind* scorer (0) and slightly above it — **not** below the 0.25 random null, which assumes an independence the data refutes (`PROTOCOL.md` §3.2a); 30 shared-FSM clusters |

**Three sentences that must travel with those numbers, and never be dropped from a summary.**

1. **C1 clears its pre-registered floor by a thin margin, and the margin is part of the result.**
   `0.772207` against `0.75` is `0.022207` of headroom. The alternative reading of the same reduction
   — a specification's AUROC pooled across its tiers instead of averaged over them — shifts the point
   estimate by **0.0124**, and **its lower bound was never computed**, because §7's frozen
   per-`(spec, tier)` registry key does not carry the cross-tier comparisons that would be required.
   The point estimates agree; the *bounds* were not shown to agree, and no summary may imply they
   were. Writing "C1 passes" without the margin beside it misreports this result.
2. **The 30 C1-int quadruples all sit at horizon 14.** The failure is measured at a single horizon
   and the statement carries that scope. `PROTOCOL.md` §4.1 does not require horizon diversity in the
   intervention cohort, so this is a property of the frozen registry rather than a defect — but
   nothing here licenses a claim about the within-spec ranking at horizons 22 or 30.
3. **A disclosure that stays visible.** While the evaluation was being built, a smoke test was run
   against the `test_structural` split to check the scoring path, when `dev` answered the same
   question at the same cost and `PROTOCOL.md` R9 confines such reads to train/dev. It printed a
   paired ranking accuracy on 256 pairs of one checkpoint. No design decision followed it — the
   reduction, the bootstrap, the success inequalities, the arm set and both CSV schemas were fixed in
   writing beforehand. The cost is that this ordering must now be taken on trust instead of deduced
   from the procedure, which is exactly why it is recorded in the plan rather than in a working log.

**What C1 does not establish**, scoped in advance by `PROTOCOL.md` §4.2: beating the event-only
control shows the model uses more than event statistics, and "the property-specific evidence comes
from C1-int, not from C1". C1-int is the half that failed. The 0.248 gain is not evidence of
property-specific reasoning, and must not be cited as such.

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

**Why C1-int failed — the attribution ablation.** §3 forbids asserting a cause without an ablation
that identifies it, so one was declared in full before being run and executed without retraining:
the same 90 rows, the same three checkpoints, the specification-property channel permuted between
rows by a fixed derangement. Reading **`R-a`** — permuted flip count **11** (pre-declared band
`[2, 12]`), permuted neither count **6** (band `[2, 10]`), both inside. The control that makes the
comparison mean anything: scoring each row against itself reproduces `results/intervention.csv` bit
for bit, 360/360 energies, max difference `0.0`.

The channel is **not** unused: all 360 energies move, 49 of 90 rows change cell, and the A-versus-B
gap difference is never exactly zero. What the ablation establishes is narrower and sharper — **a
stranger's property set produces flip statistics indistinguishable from the true one**. The real
property-to-trace correspondence buys nothing over a random one, so the failure is *non-use in a
trace-specific way*, not a sign or calibration error. Limits that travel with it: the permuted flip
count moved *up* (7 → 11, 1.6σ, inside the band — not "permutation does better", just no detectable
difference); on a count of 6 the noise is ±4.7, so "unaligned rather than inverted" is consistent
with the data rather than proved; and the permutation touched the intervention registry only, so the
statement about C1 is an inference from the shared encoder, not a second measurement.
Full numbers in `results/ablation_c1int.json` and `results/ablation_c1int.csv`.

**On C6's history**, because the audit trail should be readable without cross-referencing: goal-directed
synthesis was **cut in review** (as "C4a") for a precise reason — the plan never said how a goal enters
L3 — and was **reinstated as C6** once that gap was closed by expressing a goal as a `Reach` property in
a slot. The kill was right; the answer supplied it.

**Deferred this cycle.** **Property-axis localisation** and the transition slot: they reintroduce
multi-property generation, target-slot labels and simultaneous-violation machinery for a claim that is
near-trivial when the tier already reveals the property class. In `ISSUES.md`.

**C2's readout is pre-declared**: how `e_{t,p}` is aggregated over property slots, the energy sign,
the masks, the ranking rule, and whether the metric is exact-step, ±1, or top-k. Localisation remains
an **unsupervised diagnostic**, not a property of the architecture: global supervision of
`Σ_t Σ_p e_{t,p}` leaves the step/property allocation mathematically unidentifiable, and the
compositional-energy literature does not make internal terms interpretable.

**C1's gap is not causal.** The correct conclusion from beating the shortcut controls is that the full
model uses spec information *beyond the measured shortcuts*. Semantic attribution ("it reads the
spec") is reserved for the label-flipping spec intervention.

**C3's decoy balance is explicit**: which response counts, at which timings, in which transition
contexts, and which local n-grams must match between positives and negatives — audited before C3 is
interpreted, since the forced response in T3 positives is itself a local signal.

**C5 fairness.** Every method receives the **same invalid start and the same final hard domain**
(`H(a⁰, 3)`), the same horizon, edit radius and stopping rule, on **paired instances**. Note the
limit deliberately: the *soft* iterates of the gradient arm are not confined to that ball, so the
comparison is between **snapped outcomes**, not between search domains ([PROTOCOL.md](PROTOCOL.md)
§6.2). Budget equality uses a **pre-declared forward-pass-
equivalent formula** (validated, not merely recorded), alongside wall time, populations, restarts and
oracle calls. **Random and CEM select candidates using the arm's own energy or logit**; L1 is used
only for final evaluation — otherwise the sampling arms are silently oracle-guided.

## Model design

- **Spec encoding**: binary transition tensor, state-labelling matrix, bounded property slots. Dataset
  identity and deterministic tensor order come from the exact canonical form produced in Rock 2;
  random state relabelling remains an augmentation. The architecture still only approximates
  permutation symmetry — exact canonicalisation prevents data leakage, not architectural equivariance.
- **Energy**: bidirectional encoder (< 1M params, CPU) emitting `e_{t,p}`; `E = Σ_t Σ_p e_{t,p}`.
- **Objective**: contrastive margin loss with `α·E²` scale regularisation; **every pair built within
  the same canonical spec, horizon and regime**, T1 included.
- **Prefix training**: each truncated prefix is **re-checked by L1 and relabelled** (truncating an
  invalid T3 trace before its witness yields a *valid pending* prefix); zero-length truncation is
  forbidden.
- **Hard/soft consistency**: the energy takes **expected embeddings**. The relaxation protocol is
  **temperature-scaled softmax over event logits**, `τ ∈ {1.0, 0.5, 0.25, 0.1}` — chosen over simplex
  noise for its single scalar knob and clean `τ → 0` limit. Acceptance requires vertex equality to
  `1e-5` at one-hot inputs **and** Spearman ≥ 0.95 between soft and hard rankings at `τ = 0.5`
  ([PROTOCOL.md](PROTOCOL.md) §5).
- **Inference**: gradient descent on relaxed events, snap to symbols, **re-derive hard states from the
  snapped events**, then L1 verification. Prior art on the mechanism: SPEN
  ([Belanger & McCallum 2016](https://arxiv.org/abs/1511.06350)).

## Rocks

### Rock 1 — L2 exact differentiable control, and the semantics migration
Joint (FSM × product-monitor) propagation with rejecting sink, log semiring; event-only trace
semantics; central validation; the oracle holes closed. **Every path — oracle, generators, CLI,
encoders, figures — derives states through a single `derive_states()` function**; two implementations
would drift, and the drift would stay invisible until it changed a verdict. `SINK = -1` is a sentinel,
never a tensor index — used as one it would silently alias the last real-state slot.
*Current phase-1 code still trusts `Trace.states`, re-simulates T1 suffixes and lacks central
validation; this rock is where that is migrated, loudly rather than silently.*
**Done looks like**: L2 agrees with L1 exactly on hard traces **and** matches brute-force weighted
enumeration on interior distributions.
**Proof**: the **complete existing suite plus** `tests/test_soft.py`, containing (i) exhaustive L1
equivalence on all traces up to a small horizon for several tiny models; (ii) **interior-distribution
agreement with brute-force weighted enumeration over all event sequences on multi-property tiny
specs** — a hard-trace-only check passes even with a wrong soft calculation, since one-hot inputs
collapse the correlation to a binary verdict; (iii) stratified hand-written cases per property class
and boundary (exact deadline, overlapping triggers, undefined event, trace ending before a deadline,
forbidden initial state); (iv) explicit undefined-event mass accounting; (v) finite **non-zero**
directional derivatives at several interior points per property class; (vi) cached-successor mismatch
reclassified as a representation error, with the existing T1 generator, CLI and tests migrated.

### Rock 2 — Frozen, audited specification corpus and the splits
Rock 2 is an **offline dataset-construction pipeline**, not an online training generator. It pays the
combinatorial cost once, materialises every accepted FSM, spec and trace pair, freezes their identities
and hashes, and is never called from a training epoch. `NextImplies` remains excluded from L3 data this
cycle; the learned grammar is `Never + RespondWithin`, with `Reach` occupying the goal slot.

#### 2.1 Fixed corpus hierarchy and quotas

The unit at the top of the hierarchy is a minimal, canonical FSM, not a spec and not a trace:

```
FSM -> three specs (A/B/C) -> horizon strata -> T1/T2/T3 pairs
```

The frozen corpus contains:

| Split | Distinct FSMs | Specs per FSM | Pairs per tier and spec | Total paired examples |
|---|---:|---:|---:|---:|
| train | 120 | 3 | 32 | 34,560 |
| structural held-out | 60 | 3 | 16 | 8,640 |

The 180 generated FSMs are balanced across **minimal** state counts 4 through 10: per-size quotas may
differ by at most one because neither 120 nor 60 is divisible by seven. Horizons `{14, 22, 30}` are
represented within every spec (sub-quotas may differ by at most one) and crossed with the
property/deadline regimes as far as integer quotas permit. The three specs attached to one FSM
deliberately vary property labels, triggers, responses,
deadlines and goals while retaining the same dynamics. This breaks the one-FSM/one-spec correlation
and supplies direct same-dynamics counterexamples to a model that ignores the property encoding.
Every spec still satisfies `P_MIN..P_MAX`, `K_MAX` and the compiled `M_MAX`; every goal still passes
the non-vacuity and genuine-trade-off guards.

All three specs of an FSM, all their trace pairs and every downstream registry row are assigned
atomically to one split. Handcrafted arbiter, handshake and bounded-counter families remain a separate
transfer split and never contribute to the 120/60 structural counts.

#### 2.2 Constructive topology generation, not blind rejection sampling

Generation is stratified before any trace is sampled. Each quota cell declares minimal state count,
transition-density band, strongly connected component profile, reachable directed-diameter band,
cycle profile, self-loop band, event coverage and horizon regime. A constructor first creates a
reachable labelled core, then adds only transitions and labels compatible with the requested cell and
with the structural preconditions for T1, T2, T3 and C6. Randomness chooses among certified choices;
it does not decide whether a required witness happens to exist. A candidate failing its requested
stratum is rejected locally and cannot be silently reassigned to an easier cell.

This replaces the previous low-acceptance global rejection loop with a finite combinatorial search:
constraint propagation prunes partial transition tables; bounded BFS/product search proves the
required reachability, avoidance and deadline patterns; deterministic tie-breaking by seed and hash
makes the resulting pool byte-reproducible. The manifest records attempted and accepted candidates,
rejection reasons and acceptance rate per stratum, so constructive generation is auditable rather
than described only by an aggregate success rate.

#### 2.3 Reachability reduction, behavioural minimisation and exact identity

Before a candidate may enter the pool:

1. unreachable states are removed;
2. partition refinement minimises the deterministic labelled transition system, treating state-label
   sets as output colours and missing events as transitions to the rejecting sink;
3. the resulting minimal state count must still match the requested 4..10 quota;
4. the minimal machine is converted to a direction-preserving coloured graph: state vertices encode
   initial status and label set, and transition gadgets encode event name and edge direction;
5. a pinned `bliss` implementation produces the canonical labelling and serialisation; `fsm_hash` is
   the cryptographic hash of that serialisation and **contains no property or goal information**.

Partition refinement follows the classical DFA-minimisation principle of
[Hopcroft (1971)](https://i.stanford.edu/TR/CS-TR-71-190.html). Canonical
labelling uses individualisation-refinement as implemented by `bliss`, following
[Junttila and Kaski (2007)](https://doi.org/10.1137/1.9781611972870.13); the general practical basis and
failure modes are documented by [McKay and Piperno (2014)](https://doi.org/10.1016/j.jsc.2013.09.003).
The dependency version, options and graph-gadget encoding are frozen in the dataset provenance.

The migration is itself tested: for machines of 4..8 states, the new identity must agree with the old
exhaustive minimum-over-permutations reference; adversarial random relabellings must preserve
`fsm_hash`; label, event, direction or initial-state changes must alter the canonical serialisation
when they alter the labelled machine. No factorial algorithm remains on the production path, which
is what makes ten-state candidates practical.

#### 2.4 Exact spec certification and trace census

For each canonical FSM, a bounded exact search constructs the three specs and proves, rather than
hopes, that each required language cell is non-empty. The search operates on the product of the FSM
and the compiled deterministic property monitors and returns lexicographically deterministic shortest
witnesses. It certifies:

- legal positives and paired T1/T2/T3 negatives satisfying the counterfactual coupling contract;
- deadline and witness-position coverage across the feasible declared bins;
- a non-trivial `Reach` plan and its exact shortest safe length;
- the strict C6 inequality `cost(goal alone) < cost(goal + constraints)`;
- minimum-Hamming repairs within `B_edit = 3` for the C4 headline registry;
- the C3 local-decoy balance cells needed before C3 can be interpreted causally.

The trace search does not enumerate all `|Sigma|^T` words. Dynamic programming over the finite product
counts and backtracks representatives for semantic cells. Every candidate trace receives three
distinct identities:

1. an exact event-word hash, which removes literal duplicates;
2. a dynamics signature containing the canonical state path, transition-coverage bitset, SCC/cycle
   visits and sink status;
3. a temporal signature containing the product-monitor path, outstanding-obligation ages, trigger,
   response and witness bins, target property, tier and L1 verdict.

At least the first 24 of 32 training pairs and 12 of 16 evaluation pairs must occupy distinct
declared semantic cells before controlled repeats are allowed. A small capped number of event-level
variants inside one semantic cell may be retained to
teach invariance, but no cell may dominate a spec; exact caps and distance normalisation live in
[PROTOCOL.md](PROTOCOL.md). Reusing the same legal trace under different specs of the same FSM is not
treated as a duplicate when its monitor signature or verdict changes — it is useful evidence that the
spec matters.

#### 2.5 Structural and behavioural diversity selection

A cryptographic hash establishes equality only; **distance between hashes is meaningless**. Each
certified FSM therefore also carries a normalised diversity descriptor with state count, transition
density, in/out-degree histograms, SCC sizes, reachable diameter, cycle and self-loop statistics,
event/label coverage, bounded Weisfeiler-Lehman features, and the aggregated behavioural census from
its certified specs. Weisfeiler-Lehman features follow the labelled-graph kernel construction of
[Shervashidze et al. (2011)](https://www.jmlr.org/papers/v12/shervashidze11a.html); they are a
similarity feature, never an identity oracle.

Within each quota stratum, deterministic **farthest-first traversal** selects the requested FSMs from
the certified pool by repeatedly maximising distance to the nearest already selected machine. For a
pool of `N` candidates, `K` selected FSMs and descriptor dimension `d`, maintaining one nearest-distance
value per candidate costs `O(N*K*d)` time and `O(N*d + N)` memory; no `N x N` matrix is materialised.
This is the classical greedy `k`-center traversal of
[Gonzalez (1985)](https://doi.org/10.1016/0304-3975(85)90224-5), with deterministic `fsm_hash`
tie-breaking.

Near-cluster construction has a separate, honest worst-case cost: an exact blockwise threshold scan
over descriptor pairs costs `O(N^2*d)` time and `O(N*d + N)` persistent memory, with only one block of
pair distances live at once; union-find then forms the connected components in near-linear extra
time. The 10,000-candidate cap bounds this offline audit. It is never paid by the data loader or an
epoch, and the full distance matrix is never stored.

The descriptor is the fast first stage. A bounded synchronous-product distance between two FSMs —
comparing legality, state labels and property verdicts under the same event words — is evaluated only
for suspected nearest neighbours, final stratum candidates and cross-split leakage audits. This avoids
an exact behavioural DP for all candidate pairs while retaining an exact check at the boundary where a
near-duplicate could contaminate C1. Exact duplicates are forbidden; behavioural near-duplicates are
clustered and at most one root per proximity cluster enters the final corpus. The pool must expose at
least 1,800 certified clusters for the 180 selections and fails at 10,000 candidates if the declared
quotas remain infeasible. The deterministic `D_NEAR` rule, feature scaling and pool cap are fixed in
[PROTOCOL.md](PROTOCOL.md). Farthest-first, exact neighbour checks and all feature computation run
**once in Rock 2**, never during L3 training.

#### 2.6 C1-int is constructed exactly (option 4)

C1-int no longer relies on stochastic post-hoc resampling. Exactly 30 distinct held-out `fsm_hash`
clusters are constructed with an exact intervention pair among their A/B/C specs:

- `spec_A` and `spec_B` have the identical FSM, labelling, horizon, `RespondWithin` slot and `Reach`
  goal; exactly one `Never` slot changes its label conjunction;
- a bounded product search finds a legal `x` in `L(A) \ L(B)` and a legal `y` in
  `L(B) \ L(A)`;
- L1 independently verifies all four outcomes: A accepts `x` and rejects `y`, while B rejects `x`
  and accepts `y`;
- the two traces' derived dynamics inputs are therefore bit-identical across A/B, leaving only the
  isolated `Never` intervention to explain a ranking flip.

If either language difference is empty, that FSM is simply not C1-int-eligible; exact search
distinguishes impossibility from failed random discovery. Generation continues within the held-out
quota until **30 unique FSM clusters** pass, then freezes exactly one deterministic quadruple per
cluster in `intervention_registry`. These FSMs remain part of the 60 held-out identities, never train
examples. `fsm_hash`, not a property-dependent safety hash, is the independence, split and bootstrap
unit.

#### 2.7 Materialisation, audit and implementation order

The frozen output contains canonical FSMs, specs, paired traces, the C1-int/C4/C6 registries,
diversity descriptors, semantic signatures, split membership and a manifest recording generator,
dependency, seed and schema versions plus content hashes. Training reads this materialised dataset,
shuffles only example order and performs no topology generation, canonicalisation, exact search or
farthest-first update.

Rock 2 is implemented and gated in this order:

1. add the property-independent `fsm_hash` schema and cluster-level split/bootstrap rules;
2. implement reachable reduction, labelled-machine minimisation and the `bliss` canonical form, then
   prove equivalence to the exhaustive 4..8-state reference;
3. implement quota-stratified constructive topology generation for minimal sizes 4..10;
4. construct three specs per FSM and certify T1/T2/T3/Reach/C4/C6 cells by exact product search;
5. implement the semantic trace census, duplicate caps and 32/16 pair extraction;
6. implement diversity descriptors, farthest-first selection and targeted exact neighbour checks;
7. construct and freeze the 30-cluster isolated-`Never` C1-int registry by language-difference search;
8. materialise the 120/60 dataset, then run leakage, balance, diversity, feasibility and
   reproducibility audits twice from a clean output directory;
9. freeze [PROTOCOL.md](PROTOCOL.md), run the permitted train/dev-only L2 pilot and create the
   `pre-registration` tag before any structural-test L3 result is inspected.

**Done looks like**: a committed, byte-reproducible dataset and manifest containing exactly 120 train
and 60 structurally held-out canonical FSMs, three specs per FSM, 34,560/8,640 paired examples,
balanced minimal sizes and horizons, zero exact or near-duplicate-cluster split leakage, 30 valid
C1-int clusters, and complete C3/C4/C6 feasibility registries. The manifest publishes per-stratum
acceptance/rejection counts, unique fingerprints, nearest-neighbour distance quantiles, semantic-cell
occupancy, duplicate rates, graph statistics, witness lengths and witness-position histograms.

**Proof**: `pytest tests/test_corpus.py -q` and `ctebm data --audit` exit non-zero on any count or
balance shortfall, compiled-monitor overflow, canonical mismatch, duplicate/near-duplicate leakage,
non-atomic FSM cluster, pair-contract violation, insufficient semantic-cell occupancy, missing C1-int
language difference, failed four-way L1 intervention verdict, incomplete downstream registry or
non-byte-stable rebuild. The audit also checks that no training loader imports or invokes the
generation pipeline.

### Rock 3 — Learned energy, training, detection with controls (C1)
Encoding, `e_{t,p}` energy, margin training on same-spec pairs, L1-relabelled prefixes, expected
embeddings. **Three independently trained checkpoints**, with model, data and evaluation RNG seeds
recorded separately. Control arms: capacity-matched **event-only** model and the within-spec
ranking-flip intervention, the latter drawing on a **frozen 30-root quadruple registry** built from
held-out FSM roots only, audited for the four opposite L1 labels and identical dynamics/spec fields
except the isolated `Never` conjunction, with exactly one row per
`intervention_root_id × checkpoint_seed`. Detection rows are keyed **including
`arm`**, and every declared arm must appear in every evaluation cell — otherwise the full model and
the control silently overwrite each other while the schema check still passes. At least
`MIN_HELDOUT_FSMS = 60` distinct FSM identities contribute to every C1 headline stratum; C1-int uses
its separately guaranteed 30-FSM intervention cohort. Every confidence interval resamples FSM
clusters, never individual specs or traces.
**Done looks like**: **complete control measurements** — near-chance control performance is a *claim
outcome*, not a completion condition; discovering a shortcut is a valid scientific result, not an
unfinished rock.
**Proof**: `ctebm train --seeds 0-2 && ctebm eval` emitting **both `results/detection.csv` and
`results/intervention.csv`** — requiring only the first would let the command pass while C1-int went
unmeasured, so missing or incomplete intervention rows fail the rock — with schema and provenance
validation (commit, config, dataset and checkpoint hashes) that fails on missing cells,
NaNs, a stale checkpoint, a mismatched split manifest, or any evaluation identity found in a
checkpoint's training metadata; plus the prefix-relabelling unit test and the hard/soft consistency
test.

### Rock 4 — Baselines and step localisation (C2, C3)
Binary classifier; the fully specified local-window arm (window width, stride, positional inputs,
pooling, capacity, spec access, loss, tuning budget — matching the global arm except in receptive
field); step localisation against the oracle witness with the executable position-only baseline (the
spec-only baseline is removed — it cannot predict a position from a scalar mean label, and is
meaningless on unseen spec identities). A property-order invariance check is reported as a
**diagnostic only**: it carries no threshold and gates no claim.
**Proof**: `ctebm eval --baselines` emitting `results/baselines.csv` and `results/localisation.csv`,
every declared arm × cell × seed present, metric code unit-tested against known oracle fixtures, and
the decoy-balance audit reported before C3 is interpreted.

### Rock 5 — Repair, planning, gradient vs sampling (C4, C5, C6)
Two task families sharing one implementation and one registry, distinguished by a `task` column:
**repair** (start from an oracle-invalid trace, edit within `B_edit = 3`) and **planning** (start from
the discrete prior, produce a plan that reaches the goal without violating a constraint). Same budget,
same arms, same bootstrap; only the start point and the success criterion differ.
For planning, the exact product-automaton search supplies both **existence** and the **shortest** valid
plan, so success is reported together with a **plan-length optimality ratio** — the metric that makes
this legible as constrained planning rather than validity scoring.
Fixed-budget repair; minimum-Hamming-cost product search as the optimal-repair reference, **verified
exhaustively against brute force on tiny zero-, one- and multi-edit instances**; the full cell schema:
{margin-trained L3, L2, classifier-logit} × {gradient, random, CEM}, on a **frozen canonical
instance registry** requiring exactly one row per
`instance × objective × search × checkpoint_seed × search_seed`, where `checkpoint_seed` is
**nullable** (the model-free L2 arm has no checkpoint) and every stochastic search carries its own
independent `search_seed`. The **complete search procedures** — optimiser and learning rate, candidate
prior, simplex projection, iterate selection, CEM population/elites/smoothing, restarts, stopping,
seed aggregation, and how "best of {random, CEM}" is chosen *inside* each bootstrap resample — are
frozen in [PROTOCOL.md](PROTOCOL.md) §6, with the budget formula and the classifier score sign. The
**headline C4 registry contains only budget-feasible instances** (those the minimum-Hamming search
proves repairable within `B_edit = 3`); the rest are reported separately, and edit quality is a paired
per-instance ratio defined only on successful repairs.
**Proof**: `ctebm synth --seeds 0-2` emitting `results/synthesis.csv`, failing on any missing or
duplicate instance, verifying only **snapped-and-re-derived** traces, validating the
forward-equivalent budget formula and identical instance ids, horizons, priors, edit radii and
stopping rules across arms.

### Rock 6 — Results, figures, README
**One** script producing every figure and table directly from the `results/` CSVs — no manifest layer,
no per-value validation pass. Regenerating from the CSVs *is* the guarantee that a figure matches its
source; adding a validation layer on top would be machinery guarding against a failure mode the
regeneration already prevents. Waveform figures (signals × cycles) with per-cycle
energy underneath, on examples whose ids are **committed before evaluation** or chosen by a
deterministic outcome-blind rule — the figure spec prescribes no spike, and a flat energy on a faulty
cycle is plotted as it is. README rewritten from this plan, measured numbers only.
**Proof**: `make results && make figs` regenerating everything from `results/` without retraining.

*The pedagogical notebook is deferred to `ISSUES.md` until the results exist.*

## Rules

- Correctness > honesty > readability > speed. Metrics, thresholds and scope are never moved after the
  fact; any protocol revision is a visible commit explaining why.
- Decision rules git-tagged `pre-registration` before the core runs; calibration is train/dev-only.
- **A pre-registration lives in a COMMITTED path, never in `_private/`.** Its commit *is* its
  timestamp: a declaration git never sees carries no verifiable ordering and destroys exactly the
  guarantee it claims to offer. Learned the hard way on 2026-08-13 — the cycle-2 declaration was
  first written into `_private/plans/`, which is gitignored, and had to be moved to
  `docs/attribution-prereg.md` before it meant anything.
- Figures regenerated from `results/`, never by retraining.
- **No headline aggregate is quoted without a ventilation against the mechanism it summarises.**
  On this project the macro-average was wrong about the mechanism three times: C1's cancelled
  tiers with opposite channel dependencies, C1-int's hid that the control probes exactly one tier,
  and a third instance is carried over as an open question to the sibling repository. Ventilation
  is not a precaution, it is the measurement.
- Public artifacts in **English**; internal governance in French.
- `uv` venv, `src/` layout, no `sys.path` manipulation.
- **Publication validator exits 0 before every commit.**
- Commits carry the user's own git identity only — no AI attribution.
- Every citation link verified before insertion; no PDFs committed.
- No proprietary specification or code; all FSMs synthetic.
- **`docs/positioning.md` has been brought into line** with this plan: the skyline framing,
  "localisation for free", "gradients are unique to an EBM" and the transformer baseline are
  retracted *in place and marked as retractions*, so the correction path stays visible rather than
  being silently edited away.

## Known weaknesses

0. **Results are scoped to the generated sub-grammar.** Rock 2 excludes `NextImplies` from generation,
   so every public L3 number describes the `Never` + `RespondWithin` sub-grammar, not the full
   property language. Said that way in the README, never as "state-machine specifications".
1. Toy scale: ≤ 10 minimal states, horizons in `{14, 22, 30}`, bounded property count and `k ≤ 10`.
2. The exact methods generalise across the whole grammar; L3's contribution is amortisation and
   induction from data, not a missing capability.
3. L2 is a control, not a bound — a smoother learned energy may optimise better than the exact one.
4. The inference mechanism is prior art (SPEN 2016); the differentiators are real but narrow.
5. Localisation is not free: the step/property allocation is unidentifiable under global supervision.
6. Gradients are not unique to an EBM — hence the classifier-logit control arm.
7. Exact dynamics removes learned-model exploitation, not off-manifold behaviour of the learned energy.
8. No diffusion baseline, the nearest architectural competitor.
9. No autoregressive-transformer baseline: it tests valid-trace modelling and validates none of C1–C5.
10. **Planning is measured against an exact planner that remains unbeatable at this scale.** C6's
    claim is never "we plan better" — the product-automaton search is exact and milliseconds fast. It
    is that a *learned, spec-conditioned cost* supports gradient planning at all, and by how much it
    falls short of optimal, measured where the optimum is known.
11. No property-axis localisation this cycle.
12. C5 is scoped to the margin-trained landscape; rescue architectures are pre-declared in `ISSUES.md`.
13. C5 may simply fail, and would be published as such.
