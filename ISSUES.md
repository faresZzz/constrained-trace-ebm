# ISSUES — deferred work

Items deliberately out of the current cycle. Each records why it was deferred and what would bring it
back. Nothing here is forgotten; nothing here blocks shipping.

## Pre-declared C5 rescue arms

If the shipping arm (margin-trained energy) fails to support gradient-based repair, these are the
named next attempts — declared in advance so that trying them is not post-hoc fishing, and so that a
negative result on the shipping arm can be published on its own.

| Arm | What it changes | Source |
|---|---|---|
| End-to-end unrolled training | trains the energy *through* the unrolled inference loop, so the landscape is shaped for descent rather than for discrimination | [Belanger et al. 2017](https://arxiv.org/abs/1703.05667) |
| Input-convex energy | makes the descent well-posed by construction | [Amos et al. 2017](https://proceedings.mlr.press/v70/amos17b.html) |

*Deferred because:* the full matrix (3 training arms × 3 search methods × seeds × cells) is a
separate research project, and requiring it before any negative result may be reported invites scope
inflation. **Brought back when:** the shipping arm's C5 result exists and is negative.

## L3 induces transition propagation itself

The shipping design gives L3 the unconditional, dynamics-only FSM-state marginal from the exact soft
rollout ([PROTOCOL.md](PROTOCOL.md) §2), so it must induce only the property-monitoring and
satisfaction computation. The harder variant gives L3 **only the events and the raw transition
tensor**, forcing it to induce propagation as well. *Deferred because:* it is a strictly harder task
that would also **invalidate the exact-world-model exemption** — once L3 models the dynamics, its
off-manifold behaviour is back in play and a repair failure can no longer be attributed to the energy
alone. Shipping both would confound the two questions. **Brought back when:** the shipping variant's
C1/C1-int results exist, giving a baseline the harder variant can be measured against.

## ~~Goal-conditioned trace synthesis~~ — reinstated 2026-07-27 as C6

*Was deferred because the plan never specified how a goal enters the learned energy. That gap is now
closed: a goal is a `Reach(props, k)` property in a slot flagged `goal`, entering L3 through the same
channel as the constraints, with no goal-conditioning mechanism and no architecture change. It is
back in scope as **C6** (`PLAN.md`), because planning under constraints — not validity scoring — is
what makes this project legible to a world-model audience.*

## Property-axis localisation

Predicting *which constraint* a trace violates, in addition to which step. *Deferred because:* it is
near-trivial when a spec carries one `Never` and one `RespondWithin` and the tier already reveals the
class; making it non-trivial requires exchangeable same-class property slots in randomised order,
target-slot labels, multi-property generation and simultaneous-violation machinery — a data and
metric project of its own. A dedicated energy slot for the transition constraint (which has no
property of its own) is deferred with it. **Brought back when:** step localisation is measured and the
corpus supports exchangeable slots.

## Pedagogical notebook

The workspace standard expects a course-grade notebook (numbered sections, equations in prose then
display, a `Reading:` cell interpreting every figure, verified citations). *Deferred because:* it
documents evidence rather than producing it, and duplicating figure plumbing before the results exist
is wasted work. **Brought back when:** Rock 6 has produced the results manifest and figures.

## Baselines deliberately not implemented

Recorded here and declared in the README as honest omissions, not oversights.

- **Autoregressive transformer trained on valid traces** — tests a different question (valid-trace
  modelling) and validates none of C1–C5, for substantial implementation and tuning cost. The
  documented failure mode it would illustrate is already established in the literature
  ([Dziri et al. 2023](https://arxiv.org/abs/2305.18654),
  [PlanBench](https://arxiv.org/abs/2206.10498)).
- **Discrete diffusion / D3PM** — the nearest architectural competitor (iterative non-causal
  refinement of a whole sequence). Its absence is the most defensible criticism of this repository.
- **SAT/SMT synthesis** — redundant with the exact bounded planner at this scale, for an extra
  dependency.
- **Learned heuristics guiding an exact solver** — keeps the solver's soundness and completeness and
  uses learning only for speed. Not refuted; a different research programme.
- **LLM-judge** — an API dependency and non-deterministic results in a repository meant to be
  reproducible offline.

## Architectural improvements not attempted

- **Graph encoder for the specification**, which would enforce state-permutation equivariance instead
  of approximating it with BFS canonicalisation plus random relabelling.
- **Unbounded liveness / richer temporal logic** — the property grammar is deliberately bounded, and
  the product-monitor complexity argument depends on that bound.

## Successors to the C1-int intervention — specified, and deferred on measured grounds

Both come out of cycle 2 ([`docs/attribution-prereg.md`](docs/attribution-prereg.md),
[`docs/attribution-results.md`](docs/attribution-results.md)). They are written here as **experiments
with a design and a stated prior**, not as regrets: each has an argument for why it would work, a
number saying what it would cost, and a condition that would bring it back.

### 1. A T3-capable intervention — vary one `RespondWithin`, not one `Never`

**The construction.** Hold the FSM, the labelling, every `Never` and the `Reach` bit-identical
between spec A and spec B, and differ in exactly one **`RespondWithin`** — its deadline `k`, with
`k_A != k_B`, both inside `RESPOND_K_MIN..K_MAX`. Search the two language differences by the same
exact product-automaton BFS the current registry uses.

**Why such a cohort probes T3, symmetric to §4.1's theorem for T2.** Suppose `y` is invalid under A
and valid under B. Then `y` cannot violate a **transition** (an FSM fact, identical between A and B),
nor a **`Never`** (identical), nor the **`Reach`** (identical) — each would make `y` invalid under B
as well. Its only available violation under A is the differing `RespondWithin`, which is exactly the
T3 construction: every event legal, no forbidden state, a bounded-response deadline missed. **Any
registry built this way is 100 % T3, by the same argument that makes the current one 100 % T2.**

**Why it would be worth running.** R-c measured that T3 is the tier where the specification channel
actually carries the ordering: scrambling that channel drops T3 detection below the frozen collapse
band, while scrambling the dynamics channel *raises* it. A T3 intervention would therefore test
trace-specific conditionality on the tier where the channel demonstrably works, which the present
registry structurally cannot reach.

**The honest reserve, and it is why this is deferred.** T3 identity detection is **0.5972** — the
tier where the specification channel matters most is also the tier where the model discriminates
**worst**, barely above the event-only control's *global* level (0.539392). An intervention there
would probe conditionality on a 0.60-AUROC substrate, for a new held-out cohort, a new
pre-registration and a new audit. A near-chance outcome would be **ambiguous** between *"no
specification-conditional ordering"* and *"weak discrimination on this tier"* — a second ambiguous
negative, bought at high cost, reopening a closed unit.

**What would bring it back: a measured improvement of T3 detection.** Once T3 identity AUROC is high
enough that a chance flip rate cannot be explained by weak discrimination alone, the ambiguity
disappears and the experiment becomes worth its cost.

### 2. A synthetic discriminant for the unexplained `both` residual

**The observation left open.** With *both* structural channels permuted, detection still reaches
**0.643**, well above the separately **trained** event-only model's **0.539**. Two candidates are not
separated by R-c: the global arm's trace pathway is simply stronger than the event-only model's, or
the donor tensors — being real, in-distribution tensors — carry residual signal.

**The discriminant.** Replace the donor's tensors with **synthetic** ones rather than another row's.
If `both` falls toward 0.5, the residual-signal candidate is confirmed; if it stays near 0.64, the
trace pathway is simply better.

**The caveat that must travel with it.** Synthetic tensors are **out of distribution**, which the
whole-donor design of R-c was chosen to avoid. The two arms therefore **bracket** the answer rather
than giving it: the real-donor point is an upper bound on how much a plausible structural input can
contribute, the synthetic point a lower bound. Reporting either alone would overstate the result.
